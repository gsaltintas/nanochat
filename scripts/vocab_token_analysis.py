"""
Per-token loss analysis of a curriculum checkpoint (paper sec. 4.3, tables 2 / fig. 5-6): bits per byte of the
tokens grouped by the stage that introduced them, and by token length, on held-out text.

    python -m scripts.vocab_token_analysis --ckpt-tag vc_mono_d10_s0_v5 --tokenizer $ROOT/v5 --manifest M --tiers T --out analysis.json

Output: {lang: {"by_stage": {stage: {"bpb", "n_tokens", "byte_share"}}, "by_len": {...}}}.
Paper's claims: newer (longer) tokens have lower bpb, and the early (short) tokens get harder as the vocabulary grows.
"""
import argparse
import json
import math
import os
from collections import defaultdict

import torch

from nanochat.autoresume import latest_complete_step
from nanochat.common import get_base_dir
from nanochat.curriculum_vocab import CurriculumTokenizer
from nanochat.mixture_eval import LangEvaluator
from nanochat.mixture_loader import load_manifest
from nanochat.vocab_expand import load_model

p = argparse.ArgumentParser()
p.add_argument("--ckpt-tag", required=True)
p.add_argument("--tokenizer", required=True)
p.add_argument("--manifest", required=True)
p.add_argument("--out", required=True)
p.add_argument("--tiers", default="")
p.add_argument("--window", type=int, default=2048)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--mb", type=float, default=4.0, help="held-out MB per language")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
ckpt = os.path.join(get_base_dir(), "base_checkpoints", args.ckpt_tag)
model, _, _ = load_model(ckpt, latest_complete_step(ckpt), device)
tok = CurriculumTokenizer.from_dir(args.tokenizer)
ev = LangEvaluator(tok, load_manifest(args.manifest), args.batch, args.window, device, max_mb=args.mb)
stage_of = torch.tensor(tok.stages, device=device)
len_of = torch.tensor([len(t) for t in tok.tokens], device=device)
bucket = lambda L: torch.bucketize(L, torch.tensor([1, 2, 3, 4, 6, 8, 12, 16, 24], device=device), right=True)  # noqa: E731

out = {}
with torch.no_grad():
    for (lang, split), w in ev.windows.items():
        if split != "heldout":
            continue
        S = len(tok.stages)
        nats = torch.zeros(S, dtype=torch.float64, device=device)
        by = torch.zeros(S, dtype=torch.float64, device=device)
        cnt = torch.zeros(S, dtype=torch.float64, device=device)
        lnats = torch.zeros(12, dtype=torch.float64, device=device)
        lby = torch.zeros(12, dtype=torch.float64, device=device)
        for i in range(0, len(w), args.batch):
            row = w[i:i + args.batch].to(device)
            x, y = row[:, :-1], row[:, 1:]
            loss = model(x, y, loss_reduction="none").view(-1).double()
            y = y.reshape(-1)
            L = len_of[y]
            keep = L > 0  # drop <|bos|>
            st = stage_of[y]
            nats.index_add_(0, st[keep], loss[keep])
            by.index_add_(0, st[keep], L[keep].double())
            cnt.index_add_(0, st[keep], torch.ones_like(loss[keep]))
            b = bucket(L)
            lnats.index_add_(0, b[keep], loss[keep])
            lby.index_add_(0, b[keep], L[keep].double())
        tot = by.sum().item()
        bounds = ["1", "2", "3", "4-5", "6-7", "8-11", "12-15", "16-23", "24+"]
        out[lang] = {
            "by_stage": {int(s): {"bpb": nats[s].item() / math.log(2) / by[s].item(), "n_tokens": int(cnt[s].item()), "byte_share": by[s].item() / tot}
                         for s in range(S) if cnt[s] > 0},
            "by_len": {bounds[min(j - 1, len(bounds) - 1)]: {"bpb": lnats[j].item() / math.log(2) / lby[j].item(), "byte_share": lby[j].item() / tot}
                       for j in range(1, 12) if lby[j] > 0 and j - 1 < len(bounds)},
            "total_bpb": nats.sum().item() / math.log(2) / tot,
        }
        print(lang, json.dumps({s: round(v["bpb"], 3) for s, v in out[lang]["by_stage"].items()}), flush=True)
with open(args.out, "w") as f:
    json.dump(out, f, indent=1)
