"""
One vocabulary-curriculum update: trained checkpoint + vocab V_k -> vocab V_{k+1} + resized init weights.
Targets below the current size reduce the vocabulary by prefix slicing, without entropy sampling.

    python -m scripts.vocab_expand --ckpt-tag mix_d10_v0 --tokenizer-in $ROOT/v0 --out $ROOT/v1 --target-size 4096 \
        --stage 1 --manifest $DATA/mix5/manifest.json

Writes to --out: curriculum_vocab.json (new tokenizer), init.pt (state dict with the new rows initialised from the
model, to be passed to base_train --init-weights), expand_stats.json, DONE.
"""
import argparse
import json
import os
import time

import torch

from nanochat.autoresume import latest_complete_step
from nanochat.common import get_base_dir
from nanochat.curriculum_vocab import CurriculumTokenizer
from nanochat.mixture_loader import load_manifest, parse_tiers
from nanochat.vocab_expand import expand, load_model, reduce_state_dict, resize_state_dict, sample_windows

p = argparse.ArgumentParser()
p.add_argument("--ckpt-tag", required=True, help="model tag of the stage that was just trained")
p.add_argument("--step", type=int, default=-1, help="checkpoint step (-1 = latest complete)")
p.add_argument("--tokenizer-in", required=True)
p.add_argument("--out", required=True)
p.add_argument("--target-size", type=int, required=True, help="vocabulary size after expansion or reduction (minimum 257)")
p.add_argument("--stage", type=int, required=True, help="index of the new stage (recorded per token)")
p.add_argument("--manifest", required=True)
p.add_argument("--tiers", default="")
p.add_argument("--eps", type=float, default=0.3, help="entropy threshold in nats (paper: 0.3)")
p.add_argument("--min-count", type=int, default=5, help="minimum occurrences of a span in the sample")
p.add_argument("--embedding-init", choices=["pair_mean", "span_mean", "hidden"], default="span_mean",
               help="span_mean: arbitrary-arity spans with mean embeddings; pair_mean: legacy binary pilot; hidden: paper initialization")
p.add_argument("--max-token-bytes", type=int, default=0, help="0 = no artificial byte-length limit")
p.add_argument("--sample-mb", type=float, default=16.0, help="MB of text to run the model over")
p.add_argument("--window", type=int, default=2048)
p.add_argument("--batch", type=int, default=4, help="windows per forward (the logits are B x T x V floats)")
p.add_argument("--seed", type=int, default=12345)
args = p.parse_args()

if os.path.exists(os.path.join(args.out, "DONE")):
    print(f"{args.out} already done")
    raise SystemExit(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
t0 = time.time()
ckpt_dir = os.path.join(get_base_dir(), "base_checkpoints", args.ckpt_tag)
step = args.step if args.step >= 0 else latest_complete_step(ckpt_dir)
assert step >= 0, f"no complete checkpoint in {ckpt_dir}"
tok = CurriculumTokenizer.from_dir(args.tokenizer_in)
tok.max_token_bytes = args.max_token_bytes
model, sd, meta = load_model(ckpt_dir, step, device)
assert meta["model_config"]["vocab_size"] == tok.get_vocab_size(), "checkpoint and tokenizer disagree on the vocabulary"
if args.target_size <= tok.get_vocab_size():
    new_tok = tok.reduced(args.target_size)
    init = reduce_state_dict(sd, tok.get_vocab_size(), new_tok.get_vocab_size())
    stats = {"operation": "reduce", "removed": tok.get_vocab_size() - new_tok.get_vocab_size()}
else:
    manifest = load_manifest(args.manifest)
    window = min(args.window, model.config.sequence_len)
    windows = sample_windows(tok, manifest, parse_tiers(args.tiers), int(args.sample_mb * 1e6), window, args.seed)
    print(f"sampled {windows.shape[0]} windows of {window} tokens from {args.sample_mb} MB of text ({time.time() - t0:.0f}s)")
    new_tok, stats, rows = expand(model, tok, windows, args.target_size, args.stage, eps=args.eps, min_count=args.min_count,
                                  B=args.batch, device=device, embedding_init=args.embedding_init)
    init = resize_state_dict(sd, tok.get_vocab_size(), new_tok.get_vocab_size(), rows,
                             normalize_embeddings=args.embedding_init == "hidden")
    stats["operation"] = "expand"
os.makedirs(args.out, exist_ok=True)
torch.save(init, os.path.join(args.out, "init.pt"))
new_tok.save(args.out)
stats.update(vars(args) | {"from_step": step, "vocab_size": new_tok.get_vocab_size(), "seconds": time.time() - t0})
with open(os.path.join(args.out, "expand_stats.json"), "w") as f:
    json.dump(stats, f, indent=1)
open(os.path.join(args.out, "DONE"), "w").close()
print(json.dumps(stats))
