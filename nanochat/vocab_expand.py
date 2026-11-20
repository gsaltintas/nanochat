"""
Entropy-guided vocabulary expansion (Yu, 2025, arXiv:2502.17910, sec. 3.1) for nanochat GPT models.

Given a trained model f and text encoded with the current vocabulary V_k:
  1. run f over sample windows; e[j] = H(s_j | s_<j) is the entropy (nats) of the predictive distribution that
     produced token j;
  2. a token sequence s_a..s_b is *mergeable* if every token after the first has e[j] < eps and e[j] < e[j-1]
     (monotonically decreasing, below the threshold). Maximal runs give the candidate spans (never across <|bos|>);
  3. the most frequent not-yet-present spans (by bytes) become new tokens, up to the requested vocabulary size;
  4. default span_mean mode uses arbitrary-arity spans and the arithmetic mean of constituent rows for
     input, output, and value embeddings, without rescaling or an artificial byte cap. The legacy pair_mean
     mode uses binary merges. Optional hidden mode uses eq. (1): W_E[new] = h_b^(L)
     (final hidden state at the last token of the span,
     averaged over occurrences, rescaled to the typical embedding norm) and  W_L[new] = W_L[v_b]  (head row of the
     last token). nanochat's per-layer value embeddings, which are also indexed by token id, copy the row of v_b.
Token ids are append-only, so all old rows keep their position.
"""
import json
import os
from collections import Counter

import numpy as np
import torch

from nanochat.curriculum_vocab import BOS_ID
from nanochat.gpt import GPT, GPTConfig

PAD_TO = 64


def padded(v):
    return (v + PAD_TO - 1) // PAD_TO * PAD_TO


def load_model(ckpt_dir, step, device):
    """(model, state_dict, meta) from a nanochat base checkpoint, in eval mode."""
    sd = torch.load(os.path.join(ckpt_dir, f"model_{step:06d}.pt"), map_location="cpu")
    with open(os.path.join(ckpt_dir, f"meta_{step:06d}.json")) as f:
        meta = json.load(f)
    sd = {k.removeprefix("_orig_mod."): v for k, v in sd.items()}
    config = GPTConfig(**meta["model_config"])
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()  # builds rotary buffers etc.
    model.load_state_dict({k: v.to(device) for k, v in sd.items()}, strict=True, assign=True)
    model.eval()
    return model, sd, meta


def sample_windows(tokenizer, manifest, tiers, n_bytes, T, seed, B=16):
    """(N, T+1) int32 windows of the mixture stream, until `n_bytes` of text were drawn."""
    from nanochat.mixture_loader import mixture_data_loader
    out, got = [], 0
    for x, y, state in mixture_data_loader(tokenizer, manifest, tiers, B, T, device="cpu", seed=seed):
        out.append(torch.cat([x, y[:, -1:]], dim=1).to(torch.int32))
        got = sum(state["bytes_consumed"].values())
        if got >= n_bytes:
            break
    return torch.cat(out)


def find_spans(ent, ids, tok_len, eps, max_bytes, include_last=False):
    """
    Mergeable spans in one batch.  ent, ids: (B, T+1) numpy; ent[:, j] is the entropy of the prediction of ids[:, j]
    (ent[:, 0] unused).  Returns a list of (row, a, b) with b the last token of the span (b <= T-1: its hidden state
    must exist), spans truncated to `max_bytes` bytes and to >= 2 tokens.
    """
    B, T1 = ids.shape
    prev = np.concatenate([np.full((B, 1), np.inf, dtype=ent.dtype), ent[:, :-1]], axis=1)
    cont = (ent < eps) & (ent < prev) & (ids != BOS_ID)
    cont[:, 1:] &= ids[:, :-1] != BOS_ID  # a span never starts on <|bos|>
    cont[:, 0] = False
    if not include_last:
        cont[:, T1 - 1] = False  # hidden-state initialization needs an input position
    flat = cont.reshape(-1).astype(np.int8)
    d = np.diff(np.concatenate([[0], flat, [0]]))
    starts, ends = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]  # runs [start, end) of cont
    spans = []
    for r0, r1 in zip(starts.tolist(), ends.tolist()):
        row, a = divmod(r0 - 1, T1)
        b = a + (r1 - r0)
        cum = np.cumsum(tok_len[ids[row, a:b + 1]])
        n = int(np.searchsorted(cum, max_bytes, side="right")) if max_bytes else len(cum)
        if n >= 2:
            spans.append((row, a, a + n - 1))
    return spans


@torch.no_grad()
def _run(model, windows, B, device, hook_hidden):
    """Yield (ids, entropy, hidden|None) per batch; entropy[:, j] = H(token j | <j), hidden: (B, T, D)."""
    cap = {}
    h = model.lm_head.register_forward_hook(lambda m, i, o: cap.__setitem__("h", i[0])) if hook_hidden else None
    try:
        for i in range(0, len(windows), B):
            w = windows[i:i + B].to(device).long()
            logits = model(w[:, :-1])  # (B, T, V) float32, softcapped
            lp = torch.log_softmax(logits, dim=-1)
            ent = -(lp.exp() * lp).sum(-1)  # (B, T): entropy of the prediction of token j+1
            ent = torch.cat([torch.full_like(ent[:, :1], float("inf")), ent], dim=1)  # (B, T+1), aligned to token index
            yield w.cpu().numpy(), ent.float().cpu().numpy(), (cap["h"] if hook_hidden else None)
            del logits, lp
    finally:
        if h is not None:
            h.remove()


def _key(ids, row, a, b):
    return ids[row, a:b + 1].astype(np.int32).tobytes()


def find_pairs(ent, ids, tok_len, eps, max_bytes):
    """Adjacent pairs satisfying the entropy rule, without crossing BOS or the byte cap."""
    valid = ((ent[:, 1:-1] < eps) & (ent[:, 1:-1] < ent[:, :-2])
             & (ids[:, 1:-1] != BOS_ID) & (ids[:, :-2] != BOS_ID)
             & ((tok_len[ids[:, 1:-1]] + tok_len[ids[:, :-2]] <= max_bytes) if max_bytes else True))
    rows, starts = np.nonzero(valid)
    return [(int(r), int(a), int(a + 1)) for r, a in zip(rows, starts)]


def pack_constituents(sequences, device="cpu"):
    """Pack variable-arity source token ids; -1 denotes padding, not a token."""
    width = max((len(s) for s in sequences), default=0)
    out = torch.full((len(sequences), width), -1, dtype=torch.long, device=device)
    for i, seq in enumerate(sequences):
        out[i, :len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
    return out


def mean_source_rows(weights, sources):
    if sources.ndim == 1:
        return weights[sources]
    valid = sources >= 0
    owners = torch.arange(len(sources), device=sources.device).unsqueeze(1).expand_as(sources)[valid]
    means = torch.zeros(len(sources), weights.shape[1], device=weights.device, dtype=torch.float32)
    # Gather only real constituents, rather than K * max_span_length * width values.
    means.index_add_(0, owners, weights[sources[valid]].float())
    return means / valid.sum(1).clamp_min(1).unsqueeze(-1)


@torch.no_grad()
def expand(model, tokenizer, windows, target_size, stage, eps=0.3, min_count=5, max_bytes=None, B=4,
           emb_occurrences=64, device="cuda", log=print, embedding_init="span_mean"):
    """Return tokenizer, stats, and (input_rows, source_ids): padded spans for means, last ids for hidden."""
    max_bytes = max_bytes or tokenizer.max_token_bytes
    tok_len = np.array([len(t) for t in tokenizer.tokens], dtype=np.int64)
    want = target_size - tokenizer.get_vocab_size()
    assert want > 0, (target_size, tokenizer.get_vocab_size())
    if embedding_init not in ("pair_mean", "span_mean", "hidden"):
        raise ValueError(f"unknown embedding initialization: {embedding_init}")
    span_finder = find_pairs if embedding_init == "pair_mean" else find_spans
    if embedding_init == "span_mean":
        span_finder = lambda ent, ids, lengths, eps, limit: find_spans(ent, ids, lengths, eps, limit, include_last=True)

    # pass 1: count candidate spans (keyed by their token-id sequence)
    counts, n_tok, n_run, ent_sum = Counter(), 0, 0, 0.0
    for ids, ent, _ in _run(model, windows, B, device, hook_hidden=False):
        spans = span_finder(ent, ids, tok_len, eps, max_bytes)
        n_run += len(spans)
        n_tok += ids.shape[0] * (ids.shape[1] - 1)
        ent_sum += float(ent[:, 1:].sum())
        counts.update(_key(ids, r, a, b) for r, a, b in spans)
        if len(counts) > 4_000_000:  # keep memory bounded: singletons first
            counts = Counter({k: c for k, c in counts.items() if c > 1})
    log(f"expand: {n_tok:,} tokens, mean entropy {ent_sum / n_tok:.3f} nats, {n_run:,} mergeable spans, {len(counts):,} distinct")

    # candidates by bytes; remember the dominant last token of each
    by_bytes, last_of, constituents = Counter(), {}, {}
    for k, c in counts.items():
        seq = np.frombuffer(k, dtype=np.int32)
        bts = b"".join(tokenizer.tokens[i] for i in seq.tolist())
        if bts in tokenizer.index:
            continue
        by_bytes[bts] += c
        if bts not in last_of or c > last_of[bts][0]:
            last_of[bts] = (c, int(seq[-1]))
            constituents[bts] = seq.tolist()
    ranked = sorted(((c, b) for b, c in by_bytes.items() if c >= min_count), key=lambda x: (-x[0], x[1]))
    chosen = ranked[:want]
    new_bytes = [b for _, b in chosen]
    log(f"expand: {len(ranked):,} candidates with count >= {min_count}; adding {len(new_bytes):,} (wanted {want:,}); "
        f"count range {chosen[0][0] if chosen else 0}..{chosen[-1][0] if chosen else 0}")
    new_tok = tokenizer.extended(new_bytes, stage)
    cand_of = {b: i for i, b in enumerate(new_bytes)}
    key2cand = {}
    for k in counts:
        seq = np.frombuffer(k, dtype=np.int32)
        bts = b"".join(tokenizer.tokens[i] for i in seq.tolist())
        if bts in cand_of:
            key2cand[k] = cand_of[bts]
    last_ids = torch.tensor([last_of[b][1] for b in new_bytes], dtype=torch.long)

    if embedding_init in ("pair_mean", "span_mean"):
        weights = model.transformer.wte.weight.detach()
        sequences = [constituents[b] for b in new_bytes]
        pairs = pack_constituents(sequences, device=weights.device)
        means = mean_source_rows(weights, pairs).cpu()
        stats = {"tokens": n_tok, "mean_entropy_nats": ent_sum / n_tok, "spans": n_run,
                 "candidates": len(ranked), "added": len(new_bytes), "eps": eps,
                 "embedding_init": embedding_init, "constituent_ids": sequences,
                 "min_added_count": chosen[-1][0] if chosen else 0,
                 "median_new_len_bytes": float(np.median([len(b) for b in new_bytes])) if new_bytes else 0.0}
        return new_tok, stats, (means, pairs.cpu())

    # pass 2: mean final hidden state at the last token of each selected span
    D = model.config.n_embd
    acc = torch.zeros(len(new_bytes), D, device=device, dtype=torch.float32)
    cnt = torch.zeros(len(new_bytes), device=device)
    for ids, ent, hid in _run(model, windows, B, device, hook_hidden=True):
        rows, cols, cands = [], [], []
        for r, a, b in find_spans(ent, ids, tok_len, eps, max_bytes):
            c = key2cand.get(_key(ids, r, a, b))
            if c is not None:
                rows.append(r), cols.append(b), cands.append(c)
        if rows:
            cands_t = torch.tensor(cands, device=device)
            vec = hid[torch.tensor(rows, device=device), torch.tensor(cols, device=device)].float()
            acc.index_add_(0, cands_t, vec)
            cnt.index_add_(0, cands_t, torch.ones(len(cands), device=device))
        if len(new_bytes) and cnt.min() >= emb_occurrences:
            break
    n_missing = int((cnt == 0).sum())
    if n_missing:
        log(f"expand: {n_missing} new tokens had no hidden-state occurrence in pass 2 (fall back to last token's embedding)")
    h_mean = (acc / cnt.clamp(min=1).unsqueeze(1)).cpu()
    h_mean[(cnt == 0).cpu()] = float("nan")
    stats = {"tokens": n_tok, "mean_entropy_nats": ent_sum / n_tok, "spans": n_run, "candidates": len(ranked),
             "added": len(new_bytes), "min_added_count": chosen[-1][0] if chosen else 0, "eps": eps,
             "median_new_len_bytes": float(np.median([len(b) for b in new_bytes])) if new_bytes else 0.0,
             "mean_occurrences_pass2": float(cnt.mean()) if len(new_bytes) else 0.0}
    return new_tok, stats, (h_mean, last_ids)


def resize_state_dict(sd, old_vocab, new_vocab, new_rows, normalize_embeddings=False):
    """Append token-indexed rows; span sources average rows, scalar sources copy the last token."""
    h_mean, last_ids = new_rows
    K = new_vocab - old_vocab
    assert h_mean.shape[0] == K == last_ids.shape[0]
    Vp = padded(new_vocab)
    out = dict(sd)

    def grow(key, new_block):
        old = sd[key]
        new = torch.zeros(Vp, old.shape[1], dtype=old.dtype)
        new[:old_vocab] = old[:old_vocab]
        new[old_vocab:new_vocab] = new_block.to(old.dtype)
        out[key] = new

    wte = sd["transformer.wte.weight"]
    def source_rows(weight):
        return mean_source_rows(weight, last_ids)

    ref = wte[:old_vocab].float().norm(dim=1).mean()
    h = h_mean.clone()
    bad = torch.isnan(h).any(dim=1)
    h[bad] = source_rows(wte)[bad].float()
    if normalize_embeddings:
        h = h / h.norm(dim=1, keepdim=True).clamp(min=1e-6) * ref
    grow("transformer.wte.weight", h)
    grow("lm_head.weight", source_rows(sd["lm_head.weight"]))
    for k in sd:
        if k.startswith("value_embeds.") and k.endswith(".weight"):
            grow(k, source_rows(sd[k]))
    return out


def reduce_state_dict(sd, old_vocab, new_vocab):
    """Prefix-slice every token-indexed matrix, retaining nanochat's zero-padded allocation."""
    if not BOS_ID + 1 <= new_vocab <= old_vocab:
        raise ValueError(f"new_vocab must be between {BOS_ID + 1} and {old_vocab}")
    out = dict(sd)
    for key, old in sd.items():
        if key in ("transformer.wte.weight", "lm_head.weight") or (
                key.startswith("value_embeds.") and key.endswith(".weight")):
            if old.shape[0] < old_vocab:
                raise ValueError(f"{key} has fewer rows than old_vocab")
            new = old.new_zeros((padded(new_vocab), *old.shape[1:]))
            new[:new_vocab] = old[:new_vocab]
            out[key] = new
    return out
