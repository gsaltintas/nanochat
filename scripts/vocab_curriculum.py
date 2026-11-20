"""
Vocabulary-curriculum driver (Yu, 2025, arXiv:2502.17910) on nanochat; restartable (preemption-safe).

Curriculum chain (default): stage 0 trains from scratch on the raw-byte vocabulary (256 bytes + <|bos|>);
after every stage the vocabulary is expanded by entropy-guided merging (scripts/vocab_expand.py) to the next size in
--vocab-schedule, the checkpoint is resized (default: mean of the two constituent embedding rows) and training continues with a
fresh optimizer. Every stage runs --steps-per-stage updates of --total-batch-size tokens; vocabulary/head sizes
vary, so equal steps and tokens are only a compute proxy.
Schedule entries below the current vocabulary size perform prefix reduction instead, enabling decremental or
alternating curricula. Sizes include the 256 base bytes and BOS; expansion targets are upper bounds.

    python -m scripts.vocab_curriculum --tag mix_d10 --depth 10 --manifest $DATA/mix5/manifest.json \
        --steps-per-stage 2000 --vocab-schedule 4096,8192,16384,32768,65536

Baselines (--phase baseline --k K): the paper's "compute matching" control. A model is trained *from scratch* on the
stage-K vocabulary (the vocabulary the curriculum had at stage K) for (K+1) x steps-per-stage steps, i.e. the same
total optimizer steps as the curriculum has used when it reaches stage K. --phase bpe uses a standard BPE tokenizer
(--bpe-tokenizer) for the full (K_max+1) x steps-per-stage steps as an extra reference.

Everything is skipped if already finished, so the same command can simply be re-run after a preemption.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys

from nanochat.autoresume import latest_complete_step
from nanochat.common import get_base_dir
from nanochat.curriculum_vocab import CurriculumTokenizer

p = argparse.ArgumentParser()
p.add_argument("--tag", required=True, help="experiment tag; run tags are <tag>_v<k> / <tag>_scratch<k> / <tag>_bpe")
p.add_argument("--phase", default="chain", choices=["chain", "baseline", "bpe"])
p.add_argument("--k", type=int, nargs="*", default=[], help="baseline: stage vocabularies to train from scratch")
p.add_argument("--root", default="", help="vocabulary directory root (default: $NANOCHAT_BASE_DIR/vocab_curriculum/<tag>)")
p.add_argument("--initial-tokenizer", default="", help="optional native curriculum vocabulary seed directory (e.g. seeded BPE-4K)")
p.add_argument("--manifest", required=True)
p.add_argument("--tiers", default="")
p.add_argument("--depth", type=int, default=10)
p.add_argument("--steps-per-stage", type=int, default=2000)
p.add_argument("--vocab-schedule", default="4096,8192,16384,32768,65536", help="vocab size after each expansion")
p.add_argument("--eps", type=float, default=0.3)
p.add_argument("--min-count", type=int, default=5)
p.add_argument("--embedding-init", choices=["pair_mean", "span_mean", "hidden"], default="span_mean")
p.add_argument("--max-token-bytes", type=int, default=0, help="0 = no artificial byte-length limit")
p.add_argument("--sample-mb", type=float, default=16.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--bpe-tokenizer", default="", help="HF tokenizer.json for --phase bpe")
p.add_argument("--max-seq-len", type=int, default=2048)
p.add_argument("--device-batch-size", type=int, default=16)
p.add_argument("--total-batch-size", type=int, default=262144)
p.add_argument("--nproc", type=int, default=int(os.environ.get("GPU_COUNT", 1)), help="torchrun processes (0 = plain python, e.g. CPU tests)")
p.add_argument("--save-every", type=int, default=500)
p.add_argument("--wandb-project", default="")
p.add_argument("--wandb-group", default="")
p.add_argument("--extra", default="", help="extra base_train args for every training run")
p.add_argument("--expand-extra", default="", help="extra vocab_expand args")
args = p.parse_args()

base = get_base_dir()
root = args.root or os.path.join(base, "vocab_curriculum", args.tag)
sizes = [int(x) for x in args.vocab_schedule.split(",")]
N = args.steps_per_stage
K = len(sizes)  # stages 0..K


def sh(cmd):
    print("+", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)


def ckpt_dir(tag):
    return os.path.join(base, "base_checkpoints", tag)


def finished(tag, steps):
    return latest_complete_step(ckpt_dir(tag)) == steps and os.path.exists(os.path.join(ckpt_dir(tag), "eval_final.json"))


def train(tag, tokenizer_path, steps, data_seed, init=""):
    if finished(tag, steps):
        print(f"[skip] {tag} already trained ({steps} steps)")
        return
    launcher = f"torchrun --standalone --nproc_per_node={args.nproc} -m scripts.base_train" if args.nproc else "python -m scripts.base_train"
    cmd = (f"{launcher} --model-tag {tag} --depth {args.depth} --max-seq-len {args.max_seq_len} --window-pattern L "
           f"--device-batch-size {args.device_batch_size} --total-batch-size {args.total_batch_size} --fixed-steps {steps} "
           f"--tokenizer-path {tokenizer_path} --mixture-manifest {args.manifest} --tiers '{args.tiers}' "
           f"--data-seed {data_seed} --init-seed {42 + args.seed} --eval-every {steps} --save-every {args.save_every} "
           f"--auto-resume --keep-checkpoints 1 ")
    if init:
        cmd += f"--init-weights {init} "
    if args.wandb_project:
        cmd += f"--run {tag} --wandb-project {args.wandb_project} " + (f"--wandb-group {args.wandb_group} " if args.wandb_group else "")
    sh(cmd + args.extra)


def vdir(k):
    return os.path.join(root, f"v{k}")


def make_v0():
    if not os.path.exists(os.path.join(vdir(0), "curriculum_vocab.json")):
        t = CurriculumTokenizer.from_dir(args.initial_tokenizer) if args.initial_tokenizer else CurriculumTokenizer(max_token_bytes=args.max_token_bytes)
        t.max_token_bytes = args.max_token_bytes
        t.save(vdir(0))
        open(os.path.join(vdir(0), "DONE"), "w").close()


if args.phase == "chain":
    make_v0()
    for k in range(K + 1):
        tag = f"{args.tag}_v{k}"
        train(tag, vdir(k), N, args.seed * 1000 + k, init="" if k == 0 else os.path.join(vdir(k), "init.pt"))
        if k < K and not os.path.exists(os.path.join(vdir(k + 1), "DONE")):
            sh(f"python -m scripts.vocab_expand --ckpt-tag {tag} --tokenizer-in {vdir(k)} --out {vdir(k + 1)} "
               f"--target-size {sizes[k]} --stage {k + 1} --manifest {args.manifest} --tiers '{args.tiers}' --eps {args.eps} "
               f"--min-count {args.min_count} --embedding-init {args.embedding_init} --max-token-bytes {args.max_token_bytes} --sample-mb {args.sample_mb} "
               f"--seed {12345 + k} {args.expand_extra}")
elif args.phase == "baseline":
    for k in args.k:
        assert os.path.exists(os.path.join(vdir(k), "DONE")), f"vocabulary v{k} not built yet (run the chain first)"
        train(f"{args.tag}_scratch{k}", vdir(k), (k + 1) * N, args.seed * 1000 + 500 + k)
else:
    assert args.bpe_tokenizer
    train(f"{args.tag}_bpe", args.bpe_tokenizer, (K + 1) * N, args.seed * 1000 + 999)

results = {}
for tag in sorted(os.listdir(os.path.join(base, "base_checkpoints"))) if os.path.isdir(os.path.join(base, "base_checkpoints")) else []:
    f = os.path.join(ckpt_dir(tag), "eval_final.json")
    if tag.startswith(args.tag + "_") and os.path.exists(f):
        results[tag] = json.load(open(f))
print("finished:", {t: round(r["val_bpb_macro"], 4) for t, r in results.items()})
