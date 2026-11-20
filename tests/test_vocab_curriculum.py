"""
CPU tests for the vocabulary curriculum (tokenizer, span detection, expansion, checkpoint resize).

Run from third_party/nanochat:  python tests/test_vocab_curriculum.py        (a few seconds)
"""
import os
import random
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from nanochat.curriculum_vocab import BOS_ID, CurriculumTokenizer, get_lib
from nanochat.gpt import GPT, GPTConfig
from nanochat.vocab_expand import expand, find_pairs, find_spans, padded, reduce_state_dict, resize_state_dict, pack_constituents, mean_source_rows

TEXT = "the cat sat on the mat. Привет, мир! ที่และของ — naïve café 日本語 the cat the cat the cat\n" * 3


def make_tok(use_c=True):
    t = CurriculumTokenizer(use_c=use_c)
    return t.extended([b"th", b"the", b"the ", b"cat", b" cat", "мир".encode(), b"the cat"], 1)


def test_byte_vocab_roundtrip():
    t = CurriculumTokenizer()
    ids = t.encode(TEXT)
    assert max(ids) < 256 and t.decode(ids) == TEXT
    assert t.get_vocab_size() == 257 and t.token_bytes_list()[BOS_ID] == 0
    assert t.encode("hi", prepend="<|bos|>") == [BOS_ID, 104, 105]


def test_longest_match_and_c_equals_python():
    tc, tp = make_tok(True), make_tok(False)
    if get_lib() is None:
        print("  (no C compiler: only the Python path is exercised)")
    ids = tc.encode("the cat sat")
    assert ids[0] == tc.index[b"the cat"], "longest match must win over the/th/t"
    assert tc.decode(ids) == "the cat sat"
    rng = random.Random(0)
    toks = [bytes([b]) for b in range(256)]
    merges = []
    for _ in range(300):  # random merges over a tiny alphabet so that they actually match
        m = bytes(rng.choice(b"abc ") for _ in range(rng.randint(2, 12)))
        if m not in toks and m not in merges:
            merges.append(m)
    a = CurriculumTokenizer(use_c=True).extended(merges, 1)
    b = CurriculumTokenizer(use_c=False).extended(merges, 1)
    docs = ["".join(rng.choice("abc ") for _ in range(rng.randint(0, 400))) for _ in range(40)] + [TEXT, ""]
    assert a.encode(docs) == b.encode(docs)
    assert all(a.decode(i) == d for i, d in zip(a.encode(docs), docs))


def test_extend_keeps_ids_and_roundtrips_on_disk():
    t0 = CurriculumTokenizer()
    t1 = make_tok()
    assert t1.tokens[:257] == t0.tokens and t1.stages[257:] == [1] * 7
    with tempfile.TemporaryDirectory() as d:
        t1.save(d)
        t2 = CurriculumTokenizer.from_dir(d)
    assert t2.tokens == t1.tokens and t2.encode(TEXT) == t1.encode(TEXT)
    assert len(t1.encode(TEXT)) < len(t0.encode(TEXT))


def test_reduce_preserves_prefix_and_byte_coverage():
    tok = make_tok(False)
    reduced = tok.reduced(260)
    assert reduced.tokens == tok.tokens[:260]
    assert reduced.stages == tok.stages[:260]
    assert reduced.encode("the cat")[0] == tok.index[b"the "]
    assert reduced.decode(reduced.encode(TEXT)) == TEXT
    raw = reduced.reduced(257)
    assert raw.decode_bytes(raw._encode_bytes(bytes(range(256)))) == bytes(range(256))
    with tempfile.TemporaryDirectory() as d:
        reduced.save(d)
        restored = CurriculumTokenizer.from_dir(d, use_c=False)
    assert restored.tokens == reduced.tokens and restored.encode(TEXT) == reduced.encode(TEXT)
    for size in (0, 256, tok.get_vocab_size() + 1):
        try:
            tok.reduced(size)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted invalid vocabulary size {size}")


def test_find_spans():
    tok_len = np.ones(300, dtype=np.int64)
    inf = np.inf
    # entropies of the prediction of each token; row of 10 tokens
    ids = np.arange(10).reshape(1, 10) + 10
    ent = np.array([[inf, 2.0, 0.25, 0.1, 0.2, 0.05, 0.9, 0.2, 0.1, 0.1]])
    # j=2 (0.25<eps,<2.0) j=3 (0.1<0.25) j=4 (0.2 !< 0.1 -> stop) | j=5 (0.05<0.2 but 0.2 is not < eps... 0.2<0.3 yes) -> see below
    spans = find_spans(ent, ids, tok_len, eps=0.3, max_bytes=32)
    # runs: cont at j=2,3 ; j=4 breaks (0.2>0.1); j=5 (0.05<0.2 ok) ; j=6 (0.9 not<eps) ; j=7 (0.2<0.9 and <eps) ; j=8 (0.1<0.2) ; j=9 is last col (excluded)
    assert spans == [(0, 1, 3), (0, 4, 5), (0, 6, 8)], spans
    # byte cap truncates spans
    assert find_spans(ent, ids, tok_len, eps=0.3, max_bytes=2)[0] == (0, 1, 2)
    # never across <|bos|>
    ids2 = ids.copy()
    ids2[0, 3] = BOS_ID
    assert all(not (a <= 3 <= b) for _, a, b in find_spans(ent, ids2, tok_len, eps=0.3, max_bytes=32))


def tiny_model(vocab):
    cfg = GPTConfig(sequence_len=64, vocab_size=vocab, n_layer=2, n_head=2, n_kv_head=2, n_embd=32, window_pattern="L")
    with torch.device("meta"):
        m = GPT(cfg)
    m.to_empty(device="cpu")
    m.init_weights()
    # init_weights zeroes the output projections and gives lm_head ~0 weights: make the net non-trivial
    for p in m.parameters():
        p.data.add_(0.02 * torch.randn_like(p.data))
    return m.eval(), cfg


def test_binary_merge_entropy_rule():
    ids = np.array([[BOS_ID, 97, 98, 99, 100, 101]])
    ent = np.array([[np.inf, 2.0, 0.25, 0.1, 0.1, 0.01]])
    lens = np.ones(258, dtype=np.int64)
    assert find_pairs(ent, ids, lens, 0.3, 32) == [(0, 1, 2), (0, 2, 3)]
    assert find_pairs(ent, ids, lens, 0.3, 1) == []


def test_reduce_checkpoint_loads_and_preserves_predictions():
    torch.manual_seed(1)
    tok = CurriculumTokenizer(max_token_bytes=128, use_c=False).extended(
        [b"x" * n for n in range(2, 100)], 1)
    model, _ = tiny_model(tok.get_vocab_size())
    sd = model.state_dict()
    reduced_tok = tok.reduced(260)
    reduced_sd = reduce_state_dict(sd, tok.get_vocab_size(), reduced_tok.get_vocab_size())
    for key, weight in sd.items():
        if key in ("transformer.wte.weight", "lm_head.weight") or key.startswith("value_embeds."):
            assert reduced_sd[key].shape[0] == padded(260)
            assert torch.equal(reduced_sd[key][:260], weight[:260])
            assert torch.count_nonzero(reduced_sd[key][260:]) == 0
        else:
            assert reduced_sd[key] is weight
    reduced_model, _ = tiny_model(260)
    reduced_model.load_state_dict(reduced_sd, strict=True)
    x = torch.tensor([[BOS_ID] + reduced_tok.encode("xxx test")])
    with torch.no_grad():
        assert torch.allclose(model(x)[..., :260], reduced_model(x), atol=1e-6, rtol=1e-5)
        assert torch.isfinite(reduced_model(x[:, :-1], x[:, 1:]))
    assert sd["lm_head.weight"].shape[0] == padded(tok.get_vocab_size())


def test_expand_and_resize():
    torch.manual_seed(0)
    tok = CurriculumTokenizer()
    model, cfg = tiny_model(tok.get_vocab_size())
    docs = [TEXT * 2] * 8
    flat = []
    for ids in tok.encode(docs):
        flat += [BOS_ID] + ids
    n = (len(flat) - 1) // 64
    windows = torch.tensor(flat[: n * 64 + 1], dtype=torch.int32)[(torch.arange(n)[:, None] * 64 + torch.arange(65)[None])]
    # untrained net: entropies ~ log(257)=5.5 nats; eps=10 makes every strictly decreasing run mergeable
    new_tok, stats, rows = expand(model, tok, windows, target_size=300, stage=1, eps=10.0, min_count=2, B=4, device="cpu", log=lambda *_: None, embedding_init="pair_mean")
    V0, V1 = tok.get_vocab_size(), new_tok.get_vocab_size()
    assert V1 > V0 and V1 <= 300 and stats["added"] == V1 - V0
    assert all(len(t) >= 2 for t in new_tok.tokens[V0:]) and new_tok.stages[V0:] == [1] * (V1 - V0)
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    new_sd = resize_state_dict(sd, V0, V1, rows)
    h, last = rows
    Vp = padded(V1)
    assert new_sd["transformer.wte.weight"].shape == (Vp, 32) and new_sd["lm_head.weight"].shape == (Vp, 32)
    assert torch.equal(new_sd["transformer.wte.weight"][:V0], sd["transformer.wte.weight"][:V0])  # old rows untouched
    assert last.shape == (V1 - V0, 2)
    for i, (a, b) in enumerate(last.tolist()):
        assert new_tok.tokens[V0 + i] == tok.tokens[a] + tok.tokens[b]
    for key in ("transformer.wte.weight", "lm_head.weight"):
        expected = sd[key][last].float().mean(dim=1).to(sd[key].dtype)
        assert torch.equal(new_sd[key][V0:V1], expected)
    for k in sd:
        if k.startswith("value_embeds."):
            assert torch.equal(new_sd[k][V0:V1], sd[k][last].float().mean(dim=1).to(sd[k].dtype))
    # Mean constituent embeddings are used directly, without norm rescaling.
    cos = torch.nn.functional.cosine_similarity(new_sd["transformer.wte.weight"][V0:V1].float(), h.float(), dim=1)
    assert (cos > 0.999).all()
    # the resized weights load into a model with the new vocabulary and produce finite losses on new-vocab text
    model2, _ = tiny_model(V1)
    model2.load_state_dict(new_sd, strict=True)
    x = torch.tensor([[BOS_ID] + new_tok.encode(TEXT)[:40]])
    loss = model2(x[:, :-1], x[:, 1:])
    assert torch.isfinite(loss)


def test_unlimited_token_length_falls_back_without_changing_encoding():
    tok = CurriculumTokenizer(use_c=True).extended([b"x" * 5000], 1)
    assert tok.max_token_bytes == 0 and tok._c is None
    assert tok.encode("x" * 5000) == [257]
    assert tok.decode(tok.encode("x" * 5001)) == "x" * 5001


def test_ragged_constituent_means_ignore_padding():
    weights = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    sources = pack_constituents([[1, 2], [1, 3, 4]])
    means = mean_source_rows(weights, sources)
    assert torch.equal(means[0], weights[[1, 2]].mean(0))
    assert torch.equal(means[1], weights[[1, 3, 4]].mean(0))


def test_span_merge_grows_beyond_four_bytes_and_initializes_all_rows(monkeypatch):
    import nanochat.vocab_expand as expansion
    tok = CurriculumTokenizer(use_c=False)
    model, _ = tiny_model(257)
    ids = np.array([[BOS_ID] + list(b"abcdefghijk")])
    ent = np.array([[np.inf, 2.0, .29, .25, .21, .18, .15, .12, .09, .06, .03, .01]])

    def run(*args, **kwargs):
        yield ids, ent, None

    monkeypatch.setattr(expansion, "_run", run)
    new_tok, stats, rows = expand(model, tok, None, 258, 1, min_count=1, device="cpu", log=lambda *_: None)
    assert new_tok.tokens[-1] == b"abcdefghijk"
    assert stats["embedding_init"] == "span_mean" and len(stats["constituent_ids"][0]) == 11
    sd = model.state_dict()
    resized = resize_state_dict(sd, 257, 258, rows)
    for key in ("transformer.wte.weight", "lm_head.weight", *[k for k in sd if k.startswith("value_embeds.")]):
        expected = sd[key][list(b"abcdefghijk")].float().mean(0).to(sd[key].dtype)
        assert torch.allclose(resized[key][257], expected, atol=1e-7, rtol=1e-5)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
