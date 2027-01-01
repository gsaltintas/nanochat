"""
Train model. From root directory of the project, run as:

python -m scripts.base_train

or distributed as:

torchrun --nproc_per_node=8 -m scripts.base_train

If you are only on CPU/Macbook, you'll want to train a much much smaller LLM. Example:
python -m scripts.base_train --depth=4 --max-seq-len=512 --device-batch-size=1 --eval-tokens=512 --core-metric-every=-1 --total-batch-size=512 --num-iterations=20
"""

import os
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
import time

process_started = time.monotonic()

import gc
import json
import math
import argparse
from dataclasses import asdict
from contextlib import contextmanager

import wandb
import torch
import torch.distributed as dist

from nanochat.gpt import GPT, GPTConfig, Linear
from nanochat.dataloader import tokenizing_distributed_data_loader_bos_bestfit, tokenizing_distributed_data_loader_with_state_bos_bestfit
from nanochat.common import compute_init, compute_cleanup, print0, DummyWandb, print_banner, get_base_dir, autodetect_device_type, get_peak_flops, COMPUTE_DTYPE, COMPUTE_DTYPE_REASON, is_ddp_initialized
from nanochat.tokenizer import get_tokenizer, get_token_bytes
from nanochat.checkpoint_manager import save_checkpoint, load_checkpoint
from nanochat.loss_eval import evaluate_bpb
from nanochat.engine import Engine
from nanochat.flash_attention import HAS_FA3
from scripts.base_eval import evaluate_core
print_banner()

# -----------------------------------------------------------------------------
# CLI arguments
parser = argparse.ArgumentParser(description="Pretrain base model")
# Logging
parser.add_argument("--run", type=str, default="dummy", help="wandb run name ('dummy' disables wandb logging)")
parser.add_argument("--wandb-project", type=str, default="nanochat", help="wandb project")
parser.add_argument("--wandb-group", type=str, default="", help="wandb group (e.g. the experiment id)")
# Runtime
parser.add_argument("--device-type", type=str, default="", help="cuda|cpu|mps (empty = autodetect)")
# FP8 training
parser.add_argument("--fp8", action="store_true", help="enable FP8 training (requires H100+ GPU)")
parser.add_argument("--fp8-recipe", type=str, default="tensorwise", choices=["rowwise", "tensorwise"], help="FP8 scaling recipe: tensorwise (faster, recommended) or rowwise (more accurate but slower)")
# Model architecture
parser.add_argument("--depth", type=int, default=20, help="depth of the Transformer model")
parser.add_argument("--aspect-ratio", type=int, default=64, help="model_dim = depth * aspect_ratio")
parser.add_argument("--head-dim", type=int, default=128, help="target head dimension for attention")
parser.add_argument("--max-seq-len", type=int, default=2048, help="max context length")
parser.add_argument("--window-pattern", type=str, default="SSSL", help="sliding window pattern tiled across layers: L=full, S=half context (e.g. 'SSL')")
parser.add_argument("--no-value-embeddings", action="store_true", help="disable alternating-layer token value embeddings")
# Training horizon (only one used, in order of precedence)
parser.add_argument("--num-iterations", type=int, default=-1, help="explicit number of optimization steps (-1 = disable)")
parser.add_argument("--target-flops", type=float, default=-1.0, help="calculate num_iterations to reach target_flops (-1 = disable)")
parser.add_argument("--target-param-data-ratio", type=float, default=12, help="calculate num_iterations to maintain data:param ratio (Chinchilla=20, -1 = disable)")
# Optimization
parser.add_argument("--device-batch-size", type=int, default=32, help="per-device batch size. good number to reduce to 16,8,4,... if you OOM on VRAM.")
parser.add_argument("--total-batch-size", type=int, default=-1, help="total batch size in tokens. decent numbers are e.g. 524288. (-1 = auto-compute optimal)")
parser.add_argument("--embedding-lr", type=float, default=0.3, help="learning rate for embedding parameters (Adam)")
parser.add_argument("--unembedding-lr", type=float, default=0.008, help="learning rate for unembedding parameters (Adam)")
parser.add_argument("--weight-decay", type=float, default=0.28, help="cautious weight decay for the Muon optimizer (for weights)")
parser.add_argument("--matrix-lr", type=float, default=0.02, help="learning rate for matrix parameters (Muon)")
parser.add_argument("--scalar-lr", type=float, default=0.5, help="learning rate for scalars (resid_lambdas, x0_lambdas)")
parser.add_argument("--warmup-steps", type=int, default=40, help="number of steps for LR warmup")
parser.add_argument("--warmdown-ratio", type=float, default=0.65, help="ratio of iterations for LR warmdown")
parser.add_argument("--final-lr-frac", type=float, default=0.05, help="final LR as fraction of initial LR")
parser.add_argument("--resume-from-step", type=int, default=-1, help="resume training from this step (-1 = disable)")
parser.add_argument("--auto-resume", action="store_true", help="on start, resume from the latest *complete* checkpoint in the checkpoint dir if there is one (for preemptible jobs that are restarted with the same command); also re-attaches to the same wandb run")
parser.add_argument("--keep-checkpoints", type=int, default=1, help="after each complete checkpoint, delete older ones, keeping this many (0 = keep all)")
parser.add_argument("--input-merge-tree", default="", help="JSON BPE children for training-only stochastic input embeddings")
parser.add_argument("--hierarchical-head-layout", default="", help="JSON shortlist/tail row layout for the two-level output head")
parser.add_argument("--profile-updates", action="store_true", help="record per-update time, UTF-8 bytes and peak GPU allocation")
parser.add_argument("--count-input-bytes", action="store_true", help="count UTF-8 bytes in packed model inputs, excluding special tokens and lookahead")
parser.add_argument("--no-compile", action="store_true", help="skip torch.compile (debugging / CPU tests)")
parser.add_argument("--debug-crash-at-step", type=int, default=-1, help="TEST ONLY: hard-exit at this step to simulate a preemption")
# Evaluation
parser.add_argument("--eval-every", type=int, default=250, help="evaluate val bpb every N steps (-1 = disable)")
parser.add_argument("--eval-tokens", type=int, default=80*524288, help="number of tokens to evaluate val loss on")
parser.add_argument("--core-metric-every", type=int, default=2000, help="evaluate CORE metric every N steps (-1 = disable)")
parser.add_argument("--core-metric-max-per-task", type=int, default=500, help="examples per task for CORE metric")
parser.add_argument("--sample-every", type=int, default=2000, help="sample from model every N steps (-1 = disable)")
parser.add_argument("--save-every", type=int, default=-1, help="save checkpoints every N steps (-1 = only at end)")
# Multilingual mixture with a fixed *data* (byte) budget (see nanochat/mixture_loader.py)
parser.add_argument("--tokenizer-path", type=str, default="", help="HF tokenizer.json (dir or file); empty = nanochat's own tokenizer")
parser.add_argument("--mixture-manifest", type=str, default="", help="manifest.json from build_mixture.py; enables the mixture dataloader")
parser.add_argument("--mixture-single-pass", action="store_true", help="consume each E=1 mixture document once, masking the distributed tail")
parser.add_argument("--tiers", type=str, default="", help="repetition tier per language, e.g. rus_Cyrl=1,vie_Latn=4 (default 1)")
parser.add_argument("--init-weights", type=str, default="", help="model_*.pt-style state dict to start from (e.g. the resized checkpoint of a vocabulary-curriculum stage); ignored when resuming")
parser.add_argument("--init-optimizer", default="", help="single-rank optimizer state from a previous curriculum stage")
parser.add_argument("--init-optimizer-vocab", type=int, default=0, help="vocabulary size before the optimizer transfer")
parser.add_argument("--initial-state-out", default="", help="save untrained weights for paired trunk initialization")
parser.add_argument("--init-trunk", default="", help="initialize non-token-indexed parameters from untrained paired weights")
parser.add_argument("--init-input-embeddings", default="", help="copy the input embeddings from a model checkpoint trained with the same tokenizer; ignored when resuming")
parser.add_argument("--effective-weight-decay", type=float, default=-1, help="explicit Muon decay, bypassing token-horizon scaling")
parser.add_argument("--schedule-total-bytes", type=float, default=0, help="use byte-normalized LR/momentum/decay; 0 keeps existing schedules")
parser.add_argument("--schedule-total-steps", type=int, default=0, help="full LR/momentum/decay horizon for a staged fixed-step run")
parser.add_argument("--schedule-step-offset", type=int, default=0, help="updates completed before this fixed-step stage")
parser.add_argument("--schedule-byte-offset", type=float, default=0, help="bytes in completed stages for a continuous global schedule")
parser.add_argument("--schedule-warmup-fraction", type=float, default=0.05)
parser.add_argument("--fixed-steps", type=int, default=0, help="mixture mode: train exactly this many steps, with the LR/momentum/weight-decay schedules driven by step progress instead of byte progress (vocabulary curriculum: every stage has the same compute). Needs --total-batch-size")
parser.add_argument("--stochastic-p", type=float, default=0.0, help="StochasTok expansion proportion (0 = canonical tokenization)")
parser.add_argument("--stochastic-langs", type=str, default="", help="comma-separated languages that get stochastic tokenization (default: all but eng_Latn)")
parser.add_argument("--stochastic-from-epoch", type=int, default=1, help="first epoch (per language) on which stochastic tokenization applies")
parser.add_argument("--stochastic-raw-splits", action="store_true", help="allow splits that cut through a multi-byte character (default: character-safe only)")
parser.add_argument("--mono-tokenizers-dir", type=str, default="", help="dir with <lang>/tokenizer.json per language: documents are tokenized by their own language's tokenizer (language-local ids, no union vocab). --tokenizer-path is still the shared tokenizer")
parser.add_argument("--mono-p", type=float, default=1.0, help="probability a document uses its own language's tokenizer (else the shared one); needs --mono-tokenizers-dir")
parser.add_argument("--data-seed", type=int, default=0, help="seed for epoch shuffles and StochasTok")
parser.add_argument("--init-seed", type=int, default=42, help="seed for model initialization (compute_init always used 42; the launchers pass 42 + seed)")
parser.add_argument("--doc-log-dir", type=str, default="", help="write a per-rank SQLite log of every sampled document here")
parser.add_argument("--byte-budget-mb", type=float, default=-1, help="override the byte budget in MB (default: sum over languages of tier pool x epochs)")
parser.add_argument("--budget-log-every", type=int, default=100, help="log per-language byte-budget consumption and epochs every N steps (mixture mode)")
parser.add_argument("--lang-eval-mb", type=float, default=-1, help="cap MB per language/split for per-language bpb eval (-1 = all)")
# Output
parser.add_argument("--model-tag", type=str, default=None, help="override model tag for checkpoint directory name")
args = parser.parse_args()
if args.count_input_bytes and (not args.mixture_manifest or args.mixture_single_pass or args.mono_tokenizers_dir):
    parser.error("--count-input-bytes needs the packed mixture loader and a shared tokenizer")
if args.mixture_single_pass and (not args.mixture_manifest or args.stochastic_p != 0 or args.mono_tokenizers_dir
                                 or args.byte_budget_mb > 0 or args.doc_log_dir):
    parser.error("--mixture-single-pass needs a canonical mixture and the original manifest pools")
if args.mixture_single_pass and args.fixed_steps and (args.schedule_total_bytes or args.schedule_byte_offset):
    parser.error("--mixture-single-pass with --fixed-steps needs a step-based schedule")
if args.init_input_embeddings and args.init_weights:
    parser.error("--init-input-embeddings cannot be combined with --init-weights")
if args.schedule_total_steps or args.schedule_step_offset:
    if (args.fixed_steps <= 0 or args.schedule_step_offset < 0
            or args.schedule_step_offset + args.fixed_steps > args.schedule_total_steps
            or args.schedule_total_bytes or args.schedule_byte_offset):
        parser.error("the global step schedule needs fixed steps within its horizon and no byte schedule")
user_config = vars(args).copy()  # for logging
# -----------------------------------------------------------------------------
# Compute init and wandb logging

device_type = autodetect_device_type() if args.device_type == "" else args.device_type
ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)
if args.count_input_bytes and ddp_world_size != 1:
    parser.error("--count-input-bytes currently supports single-rank training")
master_process = ddp_rank == 0 # this process will do logging, checkpointing etc.
synchronize = torch.cuda.synchronize if device_type == "cuda" else lambda: None
get_max_memory = torch.cuda.max_memory_allocated if device_type == "cuda" else lambda: 0
if device_type == "cuda":
    gpu_device_name = torch.cuda.get_device_name(0)
    gpu_peak_flops = get_peak_flops(gpu_device_name)
    print0(f"GPU: {gpu_device_name} | Peak FLOPS (BF16): {gpu_peak_flops:.2e}")
else:
    gpu_peak_flops = float('inf')  # MFU not meaningful for CPU/MPS
print0(f"COMPUTE_DTYPE: {COMPUTE_DTYPE} ({COMPUTE_DTYPE_REASON})")

# wandb logging init
use_dummy_wandb = args.run == "dummy" or not master_process
wandb_run = DummyWandb() if use_dummy_wandb else wandb.init(project=args.wandb_project, name=args.run, group=args.wandb_group or None, config=user_config, **({"id": args.run, "resume": "allow"} if args.auto_resume else {}))

# Flash Attention status
from nanochat.flash_attention import USE_FA3
using_fa3 = USE_FA3
if using_fa3:
    print0("✓ Using Flash Attention 3: efficient, new and awesome.")
else:
    print0("!" * 80)
    if HAS_FA3 and COMPUTE_DTYPE != torch.bfloat16:
        print0(f"WARNING: Flash Attention 3 only supports bf16, but COMPUTE_DTYPE={COMPUTE_DTYPE}. Using PyTorch SDPA fallback")
    else:
        print0("WARNING: Flash Attention 3 not available, using PyTorch SDPA fallback")
    print0("WARNING: Training will be less efficient without FA3")
    if args.window_pattern != "L":
        print0(f"WARNING: SDPA has no support for sliding window attention (window_pattern='{args.window_pattern}'). Your GPU utilization will be terrible.")
        print0("WARNING: Recommend using --window-pattern L for full context attention without alternating sliding window patterns.")
    print0("!" * 80)

# -----------------------------------------------------------------------------
# Tokenizer will be useful for evaluation and also we need the vocab size to init the model
if args.tokenizer_path:
    from nanochat.curriculum_vocab import load_tokenizer  # curriculum vocab dir, else HF tokenizer.json
    tokenizer = load_tokenizer(args.tokenizer_path)
    token_bytes = tokenizer.token_bytes(device=device)
else:
    tokenizer = get_tokenizer()
    token_bytes = get_token_bytes(device=device)
vocab_size = tokenizer.get_vocab_size()
mono = None
if args.mono_tokenizers_dir:
    assert args.mixture_manifest, "per-language tokenizers need the mixture loader"
    from nanochat.mono_tokenizers import MonoTokenizers
    mono = MonoTokenizers(args.mono_tokenizers_dir, list(json.load(open(args.mixture_manifest))["languages"]))
    vocab_size = max(vocab_size, mono.get_vocab_size())  # all languages share the embedding rows 0..vocab_size-1
use_mixture = bool(args.mixture_manifest)
if use_mixture:
    assert args.tokenizer_path, "the mixture loader needs --tokenizer-path (HF tokenizer)"
    # nothing in the mixture setup uses CORE or sampling (they need nanochat's own special tokens)
    args.core_metric_every = -1
    args.sample_every = -1
    from nanochat.mixture_loader import mixture_data_loader, load_manifest, parse_tiers, total_budget_bytes
    from nanochat.mixture_eval import LangEvaluator
    from nanochat.doclog import DocLog
    manifest = load_manifest(args.mixture_manifest)
    tiers = parse_tiers(args.tiers)
    if args.mixture_single_pass and any(e != 1 for e in tiers.values()):
        parser.error("--mixture-single-pass requires E=1 for every language")
    stochastic_langs = set(args.stochastic_langs.split(",")) if args.stochastic_langs else {l for l in manifest["languages"] if l != "eng_Latn"}
    byte_budget = int(args.byte_budget_mb * 1e6) if args.byte_budget_mb > 0 else total_budget_bytes(manifest, tiers)
    print0(f"Mixture: tiers={tiers or 'all 1'} | stochastic p={args.stochastic_p} on {sorted(stochastic_langs) if args.stochastic_p > 0 else 'none'} | byte budget {byte_budget/1e6:,.0f} MB")
    lang_evaluator = LangEvaluator(tokenizer, manifest, args.device_batch_size, args.max_seq_len, device, max_mb=None if args.lang_eval_mb < 0 else args.lang_eval_mb, mono=mono, vocab_size=vocab_size)
    # Estimated token horizon (only for batch-size / weight-decay scaling and ETA): canonical tokens/byte per
    # language from the held-out windows, inflated by ~0.85*p for stochastic languages (measured in the survey).
    est_tokens, est_tokens_canonical = 0.0, 0.0
    for l, e in manifest["languages"].items():
        tpb = lang_evaluator.tpb[(l, "heldout")]  # tokens per byte over the docs actually evaluated (independent of --lang-eval-mb)
        base = e["tier_bytes"][str(tiers.get(l, 1))] * tiers.get(l, 1) * tpb
        infl = 1 + 0.85 * args.stochastic_p if (l in stochastic_langs and args.stochastic_p > 0) else 1.0
        est_tokens_canonical += base
        est_tokens += base * infl
    _byte_scale = byte_budget / total_budget_bytes(manifest, tiers)
    # Hyperparameter scaling (batch size, weight decay) must not depend on the arm, so it uses the *canonical* token
    # estimate; otherwise stochastic arms (more tokens per byte) would get a smaller weight decay than canonical.
    mixture_target_tokens = int(est_tokens_canonical * _byte_scale)
    # per-language byte budget (what the run should consume) and the size of its repetition pool
    lang_names = list(manifest["languages"])
    _scale = byte_budget / total_budget_bytes(manifest, tiers)
    lang_pool_bytes = {l: manifest["languages"][l]["tier_bytes"][str(tiers.get(l, 1))] for l in lang_names}
    lang_target_bytes = {l: lang_pool_bytes[l] * tiers.get(l, 1) * _scale for l in lang_names}
    print0("Per-language budget: " + " | ".join(
        f"{l} E={tiers.get(l, 1)} pool {lang_pool_bytes[l]/1e6:,.1f} MB -> target {lang_target_bytes[l]/1e6:,.0f} MB" for l in lang_names))
    print0(f"Estimated total training tokens: canonical {mixture_target_tokens:,} | this arm ~{int(est_tokens * _byte_scale):,} (hyperparameters scale with the canonical figure)")
else:
    byte_budget = None
    lang_evaluator = None
print0(f"Vocab size: {vocab_size:,}")

# -----------------------------------------------------------------------------
# Initialize the Model
torch.manual_seed(args.init_seed)  # compute_init seeded with 42; re-seed so that different runs can have different initializations
if device_type == "cuda":
    torch.cuda.manual_seed(args.init_seed)

head_sizes = ()
if args.hierarchical_head_layout:
    from nanochat.hierarchical_head import read_layout, pack_output_weight

    if args.fp8:
        raise ValueError("the hierarchical head does not support --fp8")
    head_order, head_sizes = read_layout(args.hierarchical_head_layout, vocab_size)

input_tree = {}
if args.input_merge_tree:
    from nanochat.merge_embeddings import read_tree

    bounds, candidates = read_tree(args.input_merge_tree, vocab_size)
    input_tree = {"input_merge_bounds": bounds, "input_merge_ids": candidates}

def build_model_meta(depth):
    """Build a model on meta device for a given depth (shapes/dtypes only, no data)."""
    # Model dim is nudged up to nearest multiple of head_dim for clean division
    # (FA3 requires head_dim divisible by 8, and this guarantees head_dim == args.head_dim exactly)
    base_dim = depth * args.aspect_ratio
    model_dim = ((base_dim + args.head_dim - 1) // args.head_dim) * args.head_dim
    num_heads = model_dim // args.head_dim
    config = GPTConfig(
        sequence_len=args.max_seq_len, vocab_size=vocab_size,
        n_layer=depth, n_head=num_heads, n_kv_head=num_heads, n_embd=model_dim,
        window_pattern=args.window_pattern,
        use_value_embeddings=not args.no_value_embeddings,
        hierarchical_head_sizes=head_sizes,
        input_merge_candidates=input_tree["input_merge_ids"].numel() if input_tree else 0,
    )
    with torch.device("meta"):
        model_meta = GPT(config)
    return model_meta

# Build the model, move to device, init the weights
model = build_model_meta(args.depth) # 1) Build on meta device (only shapes/dtypes, no data)
model_config = model.config
model_config_kwargs = asdict(model_config)
print0(f"Model config:\n{json.dumps(model_config_kwargs, indent=2)}")
model.to_empty(device=device) # 2) All tensors get storage on target device but with uninitialized (garbage) data
model.init_weights() # 3) All tensors get initialized
for name, tensor in input_tree.items():
    getattr(model, name).copy_(tensor)
if head_sizes:
    model.head_token_positions.copy_(head_order.argsort())

# If we are resuming, overwrite the model parameters with those of the checkpoint
base_dir = get_base_dir()
output_dirname = args.model_tag if args.model_tag else f"d{args.depth}" # e.g. d12
checkpoint_dir = os.path.join(base_dir, "base_checkpoints", output_dirname)
if args.auto_resume and args.resume_from_step == -1:
    from nanochat.autoresume import latest_complete_step
    _found = latest_complete_step(checkpoint_dir)
    if _found >= 0:
        args.resume_from_step = _found
        print0(f"Auto-resume: latest complete checkpoint is step {_found}")
    else:
        print0("Auto-resume: no complete checkpoint yet, starting from scratch")
resuming = args.resume_from_step != -1
if not resuming and args.init_trunk and not args.init_weights:
    _trunk = torch.load(args.init_trunk, map_location=device)
    _current = model.state_dict()
    for _key in _current:
        if (_key not in ("transformer.wte.weight", "lm_head.weight")
                and not _key.startswith("value_embeds.") and _key not in input_tree):
            _current[_key] = _trunk[_key]
    model.load_state_dict(_current, strict=True)
    del _trunk, _current
if not resuming and args.init_input_embeddings:
    print0(f"Initializing input embeddings from {args.init_input_embeddings}")
    donor = torch.load(args.init_input_embeddings, map_location="cpu", mmap=True, weights_only=True)
    src_embeddings = donor.get("transformer.wte.weight", donor.get("_orig_mod.transformer.wte.weight"))
    dst_embeddings = model.transformer.wte.weight
    if src_embeddings is None or src_embeddings.shape != dst_embeddings.shape:
        raise ValueError(f"input embeddings in {args.init_input_embeddings} must have shape {tuple(dst_embeddings.shape)}")
    with torch.no_grad():
        dst_embeddings.copy_(src_embeddings)
    del donor, src_embeddings, dst_embeddings
if not resuming and args.initial_state_out and master_process:
    os.makedirs(os.path.dirname(os.path.abspath(args.initial_state_out)), exist_ok=True)
    torch.save(model.state_dict(), args.initial_state_out)
if resuming:
    print0(f"Resuming optimization from step {args.resume_from_step}")
    model_data, optimizer_data, meta_data = load_checkpoint(checkpoint_dir, args.resume_from_step, device, load_optimizer=True, rank=ddp_rank)
    if head_sizes:
        saved_sizes = meta_data["model_config"].get("hierarchical_head_sizes", ())
        saved_positions = model_data.get("head_token_positions")
        if (tuple(saved_sizes) != head_sizes or saved_positions is None
                or not torch.equal(saved_positions, model.head_token_positions)):
            raise ValueError("hierarchical head layout changed on resume")
    for name in input_tree:
        if name not in model_data or not torch.equal(model_data[name], getattr(model, name)):
            raise ValueError("BPE input merge tree changed on resume")
    model.load_state_dict(model_data, strict=True, assign=True)
    del model_data # free up this memory after the copy
elif args.init_weights:
    print0(f"Initializing weights from {args.init_weights}")
    _sd = torch.load(args.init_weights, map_location=device)
    _sd = {k.removeprefix("_orig_mod."): v for k, v in _sd.items()}
    if head_sizes:
        if "head_token_positions" in _sd:
            raise ValueError("use --auto-resume to continue a hierarchical checkpoint; --init-weights expects dense weights")
        _sd["lm_head.weight"] = pack_output_weight(_sd["lm_head.weight"], head_order,
                                                   head_sizes, model.lm_head.weight.size(0))
        _sd["head_token_positions"] = model.head_token_positions
    for name in input_tree:
        _sd[name] = getattr(model, name)
    model.load_state_dict(_sd, strict=True, assign=True)
    del _sd

# -----------------------------------------------------------------------------
# FP8 training initialization and management (this has to be done before torch.compile)

# Convert Linear layers to Float8Linear if --fp8 is set
if args.fp8:
    if device_type != "cuda":
        print0("Warning: FP8 training requires CUDA, ignoring --fp8 flag")
    else:
        # our custom fp8 is simpler than torchao, written for exact API compatibility
        from nanochat.fp8 import Float8LinearConfig, convert_to_float8_training
        # from torchao.float8 import Float8LinearConfig, convert_to_float8_training
        import torch.nn as nn

        # Filter: dims must be divisible by 16 (FP8 hardware requirement) large enough
        def fp8_module_filter(mod: nn.Module, fqn: str) -> bool:
            if not isinstance(mod, nn.Linear):
                return False
            if mod.in_features % 16 != 0 or mod.out_features % 16 != 0:
                return False
            if min(mod.in_features, mod.out_features) < 128:
                return False
            return True

        fp8_config = Float8LinearConfig.from_recipe_name(args.fp8_recipe)
        num_linear = sum(1 for m in model.modules() if isinstance(m, nn.Linear))
        convert_to_float8_training(model, config=fp8_config, module_filter_fn=fp8_module_filter)
        num_fp8 = sum(1 for m in model.modules() if 'Float8' in type(m).__name__)
        num_skipped = num_linear - num_fp8
        print0(f"✓ FP8 training enabled ({args.fp8_recipe} scaling) - converted {num_fp8}/{num_linear} linear layers, skipped {num_skipped} (too small)")

# Context manager to temporarily disable FP8 so that model evaluation remains in BF16
@contextmanager
def disable_fp8(model):
    """Temporarily swap Float8Linear modules with nn.Linear for BF16 evaluation.

    CastConfig is a frozen dataclass, so we can't mutate scaling_type. Instead,
    we swap out Float8Linear modules entirely and restore them after.
    """
    import torch.nn as nn

    # Find all Float8Linear modules and their locations
    fp8_locations = []  # list of (parent_module, attr_name, fp8_module)
    for name, module in model.named_modules():
        if 'Float8' in type(module).__name__:
            if '.' in name:
                parent_name, attr_name = name.rsplit('.', 1)
                parent = model.get_submodule(parent_name)
            else:
                parent = model
                attr_name = name
            fp8_locations.append((parent, attr_name, module))

    if not fp8_locations:
        yield  # No FP8 modules, nothing to do
        return

    # Swap Float8Linear -> Linear (our custom class that casts weights to match input dtype)
    # Use device="meta" to avoid VRAM spike - the weight tensor will be swapped in afterwards
    for parent, attr_name, fp8_module in fp8_locations:
        linear = Linear(
            fp8_module.in_features,
            fp8_module.out_features,
            bias=fp8_module.bias is not None,
            device="meta",  # Use meta device to avoid unnecessary VRAM allocation
            dtype=fp8_module.weight.dtype,
        )
        linear.weight = fp8_module.weight  # share, don't copy
        if fp8_module.bias is not None:
            linear.bias = fp8_module.bias
        setattr(parent, attr_name, linear)

    try:
        yield
    finally:
        # Restore Float8Linear modules
        for parent, attr_name, fp8_module in fp8_locations:
            setattr(parent, attr_name, fp8_module)

# -----------------------------------------------------------------------------
# Compile the model

orig_model = model # original, uncompiled model, for saving raw model state_dict and for inference/evaluation (because the shapes may change shape)
model = model if args.no_compile else torch.compile(model, dynamic=False) # the inputs to model will never change shape so dynamic=False is safe

# -----------------------------------------------------------------------------
# Scaling laws and muP extrapolations to determine the optimal training horizon, batch size, learning rates, weight decay.

# Get the parameter counts of our model
param_counts = model.num_scaling_params()
print0(f"Parameter counts:")
for key, value in param_counts.items():
    print0(f"{key:24s}: {value:,}")
num_params = param_counts['total']
num_flops_per_token = model.estimate_flops()
print0(f"Estimated FLOPs per token: {num_flops_per_token:e}")

# 1) Use scaling laws to determine the optimal training horizon in tokens
# The compute-optimal models satisfy the Tokens:Params ratio of --target-param-data-ratio (derived experimentally via scaling laws analysis).
# We've already initialized the model so we have Params. Optimal Tokens is now simply target-param-data-ratio * Params
def get_scaling_params(m):
    # As for which params to use exactly, transformer matrices + lm_head gives cleanest scaling laws (see dev/LOG.md Jan 27, 2026)
    params_counts = m.num_scaling_params()
    scaling_params = params_counts['transformer_matrices'] + params_counts['lm_head']
    return scaling_params
num_scaling_params = get_scaling_params(model)
if args.fixed_steps > 0:
    assert use_mixture and args.total_batch_size > 0, "--fixed-steps needs the mixture loader and an explicit --total-batch-size"
    mixture_target_tokens = args.fixed_steps * args.total_batch_size
target_tokens = mixture_target_tokens if use_mixture else int(args.target_param_data_ratio * num_scaling_params) # optimal tokens for the model we are about to train

# Our reference model is d12, this is where a lot of hyperparameters are tuned and then transfered to higher depths (muP style)
d12_ref = build_model_meta(12) # creates the model on meta device
D_REF = args.target_param_data_ratio * get_scaling_params(d12_ref) # compute-optimal d12 training horizon in tokens (measured empirically)
B_REF = 2**19 # optimal batch size at d12 ~= 524,288 tokens (measured empirically)

# 2) Now that we have the token horizon, we can calculate the optimal batch size
# We follow the Power Lines paper (Bopt ∝ D^0.383), ref: https://arxiv.org/abs/2505.13738
# The optimal batch size grows as approximately D^0.383, so e.g. if D doubles from d12 to d24, B should grow by 2^0.383 ≈ 1.3x.
total_batch_size = args.total_batch_size # user-provided override is possible
if total_batch_size == -1:
    batch_size_ratio = target_tokens / D_REF
    predicted_batch_size = B_REF * batch_size_ratio ** 0.383
    total_batch_size = 2 ** round(math.log2(predicted_batch_size)) # clamp to nearest power of 2 for efficiency
    print0(f"Auto-computed optimal batch size: {total_batch_size:,} tokens")

# 3) Knowing the batch size, we can now calculate a learning rate correction (bigger batch size allows higher learning rates)
batch_lr_scale = 1.0
batch_ratio = total_batch_size / B_REF # B/B_ref
if batch_ratio != 1.0:
    # SGD: linear scaling with batch size is standard (not used in nanochat)
    # AdamW: sqrt scaling is standard: η ∝ √(B/B_ref)
    # Muon: we will use the same scaling for Muon as for AdamW: η ∝ √(B/B_ref) (not studied carefully, assumption!)
    batch_lr_scale = batch_ratio ** 0.5 # η ∝ √(B/B_ref)
    print0(f"Scaling LRs by {batch_lr_scale:.4f} for batch size {total_batch_size:,} (reference: {B_REF:,})")

# 4) Knowing the batch size and the token horizon, we can now calculate the appropriate weight decay scaling
# We adopt the T_epoch framework from https://arxiv.org/abs/2405.13698
# Central idea of the paper is that T_epoch = B/(η·λ·D) should remain constant.
# Above, we used learning rate scaling η ∝ √(B/B_ref). So it's a matter of ~10 lines of math to derive that to keep T_epoch constant, we need:
# λ = λ_ref · √(B/B_ref) · (D_ref/D)
# Note that these papers study AdamW, *not* Muon. We are blindly following AdamW theory for scaling hoping it ~works for Muon too.
weight_decay_scaled = args.weight_decay * math.sqrt(total_batch_size / B_REF) * (D_REF / target_tokens)
if args.effective_weight_decay >= 0:
    weight_decay_scaled = args.effective_weight_decay
if weight_decay_scaled != args.weight_decay:
    print0(f"Scaling weight decay from {args.weight_decay:.6f} to {weight_decay_scaled:.6f} for depth {args.depth}")

# -----------------------------------------------------------------------------
# Initialize the Optimizer (combined MuonAdamW: Muon for matrix params, AdamW for rest)
optimizer = model.setup_optimizer(
    # AdamW hyperparameters
    unembedding_lr=args.unembedding_lr * batch_lr_scale,
    embedding_lr=args.embedding_lr * batch_lr_scale,
    scalar_lr=args.scalar_lr * batch_lr_scale,
    # Muon hyperparameters
    matrix_lr=args.matrix_lr * batch_lr_scale,
    weight_decay=weight_decay_scaled,
)

if resuming:
    optimizer.load_state_dict(optimizer_data)
    del optimizer_data
elif args.init_optimizer:
    from nanochat.curriculum_optim import import_optimizer
    _optim_path = args.init_optimizer
    if ddp_world_size > 1:
        if not _optim_path.endswith("_rank0.pt"):
            raise ValueError("--init-optimizer must name the rank0 checkpoint")
        _optim_path = _optim_path[:-len("_rank0.pt")] + f"_rank{ddp_rank}.pt"
    _optim = torch.load(_optim_path, map_location="cpu")
    import_optimizer(optimizer, orig_model, _optim, args.init_optimizer_vocab, vocab_size)
    del _optim
    print0(f"Carried optimizer moments from {args.init_optimizer}")

# -----------------------------------------------------------------------------
# GradScaler for fp16 training (bf16/fp32 don't need it — bf16 has the same exponent range as fp32)
scaler = torch.amp.GradScaler() if COMPUTE_DTYPE == torch.float16 else None
if scaler is not None:
    print0("GradScaler enabled for fp16 training")

# -----------------------------------------------------------------------------
# Initialize the DataLoaders for train/val
dataloader_resume_state_dict = None if not resuming else meta_data["dataloader_state_dict"]
if resuming and use_mixture:
    from nanochat.autoresume import load_loader_state
    _per_rank = load_loader_state(checkpoint_dir, args.resume_from_step, ddp_rank)  # each rank resumes its own shard of the stream
    assert _per_rank is not None, f"missing loader state for rank {ddp_rank} at step {args.resume_from_step}"
    dataloader_resume_state_dict = _per_rank
doclog = None
if args.mixture_single_pass:
    from nanochat.single_pass import SinglePassMixture
    finite_loader = SinglePassMixture(tokenizer, manifest, args.device_batch_size, args.max_seq_len,
                                      ddp_rank, ddp_world_size, args.data_seed, dataloader_resume_state_dict)
    dataloader_state_dict = finite_loader.stats()
elif use_mixture:
    if args.doc_log_dir:
        doclog = DocLog(args.doc_log_dir, args.model_tag or f"d{args.depth}", ddp_rank, fresh=not resuming)
    train_loader = mixture_data_loader(
        tokenizer, manifest, tiers, args.device_batch_size, args.max_seq_len, device=device, seed=args.data_seed,
        stochastic_p=args.stochastic_p, stochastic_langs=stochastic_langs, stochastic_from_epoch=args.stochastic_from_epoch,
        char_safe=not args.stochastic_raw_splits, doclog=doclog, mono=mono, mono_p=args.mono_p, resume_state_dict=dataloader_resume_state_dict)
else:
    train_loader = tokenizing_distributed_data_loader_with_state_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="train", device=device, resume_state_dict=dataloader_resume_state_dict)
    build_val_loader = lambda: tokenizing_distributed_data_loader_bos_bestfit(tokenizer, args.device_batch_size, args.max_seq_len, split="val", device=device)
if resuming and use_mixture and doclog is not None:
    doclog.truncate_after(dataloader_resume_state_dict["batch_idx"] + 1)  # drop rows logged after the checkpoint (they will be re-logged)
if not args.mixture_single_pass:
    x, y, dataloader_state_dict = next(train_loader) # kick off load of the very first batch of data

# -----------------------------------------------------------------------------
# Calculate the number of iterations we will train for and set up the various schedulers

# num_iterations: either it is given, or from target flops, or from target data:param ratio (in that order)
assert args.num_iterations > 0 or args.target_param_data_ratio > 0 or args.target_flops > 0
if args.num_iterations > 0:
    # Override num_iterations to a specific value if given
    num_iterations = args.num_iterations
    print0(f"Using user-provided number of iterations: {num_iterations:,}")
elif args.target_flops > 0:
    # Calculate the number of iterations from the target flops (used in scaling laws analysis, e.g. runs/scaling_laws.sh)
    num_iterations = round(args.target_flops / (num_flops_per_token * total_batch_size))
    print0(f"Calculated number of iterations from target FLOPs: {num_iterations:,}")
elif args.target_param_data_ratio > 0:
    # Calculate the number of iterations from the target param data ratio (the most common use case)
    num_iterations = target_tokens // total_batch_size
    print0(f"Calculated number of iterations from target data:param ratio: {num_iterations:,}")
else:
    raise ValueError("No training horizon specified")
total_tokens = total_batch_size * num_iterations # the actual number of tokens we will train for
print0(f"Total number of training tokens: {total_tokens:,}")
print0(f"Tokens : Scaling params ratio: {total_batch_size * num_iterations / num_scaling_params:.2f}") # e.g. Chinchilla was ~20
print0(f"Total training FLOPs estimate: {num_flops_per_token * total_tokens:e}")

# In mixture mode the horizon is a fixed number of *bytes*: `byte_frac` (bytes consumed / byte budget,
# all-reduced so every rank agrees) drives warmdown, momentum and weight decay; the number of steps
# then depends on how many tokens the arm produces per byte. `max_iterations` is only a safety stop.
byte_frac = 0.0
if resuming and use_mixture:  # schedules depend on progress, so restore it before the first step
    _b = torch.tensor(sum(dataloader_resume_state_dict["bytes_consumed"].values()), device=device)
    if is_ddp_initialized():
        dist.all_reduce(_b, op=dist.ReduceOp.SUM)
    byte_frac = _b.item() / byte_budget
    if args.fixed_steps > 0:
        byte_frac = args.resume_from_step / args.fixed_steps
    unit = "update" if args.fixed_steps > 0 else "byte"
    print0(f"Resumed at step {args.resume_from_step}: {byte_frac*100:.1f}% of the {unit} budget already consumed")
max_iterations = int(1.3 * num_iterations) + 10

# Learning rate schedule (linear warmup, constant, linear warmdown)
def global_schedule_progress(it):
    if args.schedule_total_steps:
        return min(1.0, (args.schedule_step_offset + it) / args.schedule_total_steps)
    if args.schedule_total_bytes:
        return min(1.0, (args.schedule_byte_offset + byte_frac * byte_budget) / args.schedule_total_bytes)
    return None


def get_lr_multiplier(it):
    progress = global_schedule_progress(it)
    if progress is not None:
        if progress < args.schedule_warmup_fraction:
            return max(1e-3, progress / args.schedule_warmup_fraction)
        remaining = min(1.0, (1 - progress) / args.warmdown_ratio)
        return args.final_lr_frac + (1 - args.final_lr_frac) * remaining
    warmup_iters = args.warmup_steps
    if use_mixture:
        if it < warmup_iters:
            return (it + 1) / warmup_iters
        if byte_frac <= 1 - args.warmdown_ratio:
            return 1.0
        progress = min(1.0, (1 - byte_frac) / args.warmdown_ratio)
        return progress * 1.0 + (1 - progress) * args.final_lr_frac
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    if it < warmup_iters:
        return (it + 1) / warmup_iters
    elif it <= num_iterations - warmdown_iters:
        return 1.0
    else:
        progress = (num_iterations - it) / warmdown_iters
        return progress * 1.0 + (1 - progress) * args.final_lr_frac

# Momentum scheduler for Muon optimizer (warms up to 0.97, warms down to 0.90 during LR warmdown)
def get_muon_momentum(it):
    progress = global_schedule_progress(it)
    if progress is not None:
        if progress < args.schedule_warmup_fraction:
            return 0.85 + 0.12 * progress / args.schedule_warmup_fraction
        if progress >= 1 - args.warmdown_ratio:
            return 0.97 - 0.07 * (progress - (1 - args.warmdown_ratio)) / args.warmdown_ratio
        return 0.97
    if use_mixture:
        if it < 400:
            f = it / 400
            return (1 - f) * 0.85 + f * 0.97
        if byte_frac >= 1 - args.warmdown_ratio:
            progress = min(1.0, (byte_frac - (1 - args.warmdown_ratio)) / args.warmdown_ratio)
            return 0.97 * (1 - progress) + 0.90 * progress
        return 0.97
    warmdown_iters = round(args.warmdown_ratio * num_iterations)
    warmdown_start = num_iterations - warmdown_iters
    if it < 400:
        warm = it / 400
        return (1 - warm) * 0.85 + warm * 0.97
    elif it >= warmdown_start:
        progress = (it - warmdown_start) / warmdown_iters
        return 0.97 * (1 - progress) + 0.90 * progress
    else:
        return 0.97

# Weight decay scheduler for Muon optimizer (cosine decay to zero over the course of training)
def get_weight_decay(it):
    progress = global_schedule_progress(it)
    if progress is not None:
        return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * progress))
    if use_mixture:
        return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * min(byte_frac, 1.0)))
    return weight_decay_scaled * 0.5 * (1 + math.cos(math.pi * it / num_iterations))

# -----------------------------------------------------------------------------
# Training loop

# Loop state (variables updated by the training loop)
if not resuming:
    step = 0
    val_bpb = None # will be set if eval_every > 0
    min_val_bpb = float("inf")
    smooth_train_loss = 0 # EMA of training loss
    total_training_time = 0 # total wall-clock time of training
else:
    step = meta_data["step"]
    loop_state = meta_data["loop_state"]
    val_bpb = meta_data["val_bpb"]
    min_val_bpb = loop_state["min_val_bpb"]
    smooth_train_loss = loop_state["smooth_train_loss"]
    total_training_time = loop_state["total_training_time"]
profile_wall_offset = loop_state.get("profile_wall_seconds", 0.0) if resuming else 0.0
input_bytes = None
if args.count_input_bytes:
    initial_bytes = loop_state["input_bytes"] if resuming else 0
    input_bytes = torch.tensor(initial_bytes, dtype=torch.int64, device=device)

# Figure out the needed gradient accumulation micro-steps to reach the desired total batch size per step
tokens_per_fwdbwd = args.device_batch_size * args.max_seq_len # tokens per iteration for a single rank
world_tokens_per_fwdbwd = tokens_per_fwdbwd * ddp_world_size # total tokens per iteration for all ranks
assert total_batch_size % world_tokens_per_fwdbwd == 0, f"total_batch_size ({total_batch_size}) must be a multiple of {world_tokens_per_fwdbwd}."
grad_accum_steps = total_batch_size // world_tokens_per_fwdbwd
print0(f"Tokens / micro-batch / rank: {args.device_batch_size} x {args.max_seq_len} = {tokens_per_fwdbwd:,}")
print0(f"Tokens / micro-batch: {world_tokens_per_fwdbwd:,}")
print0(f"Total batch size {total_batch_size:,} => gradient accumulation steps: {grad_accum_steps}")

def budget_report(state):
    """Per-language byte-budget consumption and epochs, summed over ranks. Every rank must call this."""
    counts = torch.tensor([[state["bytes_consumed"][l], state["tokens_consumed"][l]] for l in lang_names], dtype=torch.float64, device=device)
    if is_ddp_initialized():
        dist.all_reduce(counts, op=dist.ReduceOp.SUM)
    log, parts = {}, []
    for l, (b, t) in zip(lang_names, counts.cpu().tolist()):
        frac_l, epochs_l = b / lang_target_bytes[l], b / lang_pool_bytes[l]  # epochs = fractional passes over the tier pool
        log.update({f"budget/{l}/bytes_mb": b / 1e6, f"budget/{l}/bytes_frac": frac_l, f"budget/{l}/epochs": epochs_l,
                    f"budget/{l}/tokens": t, f"budget/{l}/tokens_per_byte": t / max(b, 1.0),
                    f"budget/{l}/epoch_counter_rank0": state["epochs"][l]})
        parts.append(f"{l[:3]} {100 * frac_l:5.1f}% ({epochs_l:.2f}/{tiers.get(l, 1)} ep, {t / 1e6:.0f}M tok)")
    return log, "budget | " + " | ".join(parts)

# Go!
while True:
    last_step = (byte_frac >= 1.0 or (not args.mixture_single_pass and step >= max_iterations)) if use_mixture else (step == num_iterations) # loop runs one extra time so that we can eval/save at the end
    flops_so_far = num_flops_per_token * total_batch_size * step
    if last_step and args.mixture_single_pass and not args.fixed_steps:
        coverage = torch.tensor([[dataloader_state_dict["docs_consumed"][l], dataloader_state_dict["bytes_consumed"][l]]
                                 for l in lang_names], device=device)
        if ddp:
            dist.all_reduce(coverage, op=dist.ReduceOp.SUM)
        expected = [[manifest["languages"][l]["tier_docs"]["1"], lang_pool_bytes[l]] for l in lang_names]
        if coverage.tolist() != expected:
            raise RuntimeError("Single-pass coverage differs from the manifest")
        print0(f"Single-pass coverage verified: {sum(d for d, _ in expected):,} documents, {byte_budget:,} bytes")

    # once in a while: evaluate the val bpb (all ranks participate)
    if args.eval_every > 0 and (last_step or step % args.eval_every == 0):
        model.eval()
        if use_mixture:
            with disable_fp8(model):
                lang_bpb = lang_evaluator.evaluate(model, token_bytes)
            held = [v for k, v in lang_bpb.items() if k.startswith("heldout/")]
            val_bpb = sum(held) / len(held)  # macro average over languages
            print0(f"Step {step:05d} | " + " | ".join(f"{k}: {v:.4f}" for k, v in sorted(lang_bpb.items())))
            wandb_run.log({"step": step, **{f"lang/{k}": v for k, v in lang_bpb.items()}})
            if last_step:
                _global_bytes = torch.tensor(sum(dataloader_state_dict["bytes_consumed"].values()), dtype=torch.float64, device=device)
                if ddp:
                    dist.all_reduce(_global_bytes, op=dist.ReduceOp.SUM)
            if last_step and master_process:  # machine-readable end-of-run result (also marks a finished stage)
                _bytes = sum(dataloader_state_dict["bytes_consumed"].values())
                _tmp = os.path.join(checkpoint_dir, "eval_final.json.tmp")
                os.makedirs(checkpoint_dir, exist_ok=True)
                with open(_tmp, "w") as _f:
                    json.dump({"step": step, "vocab_size": vocab_size, "depth": args.depth, "val_bpb_macro": sum(held) / len(held),
                               "lang_bpb": lang_bpb, "bytes_consumed_rank0": _bytes, "total_batch_size": total_batch_size,
                               "bytes_consumed_global": _global_bytes.item(), "world_size": ddp_world_size,
                               "tokens_per_byte": {l: lang_evaluator.tpb[(l, "heldout")] for l in lang_names},
                               **({"input_bytes": input_bytes.item()} if input_bytes is not None else {})}, _f, indent=1)
                os.replace(_tmp, os.path.join(checkpoint_dir, "eval_final.json"))
        else:
            val_loader = build_val_loader()
            eval_steps = args.eval_tokens // (args.device_batch_size * args.max_seq_len * ddp_world_size)
            with disable_fp8(model):
                val_bpb = evaluate_bpb(model, val_loader, eval_steps, token_bytes)
        print0(f"Step {step:05d} | Validation bpb: {val_bpb:.6f}")
        if args.profile_updates and master_process:
            elapsed = profile_wall_offset + time.monotonic() - process_started
            print0("PROFILE_EVAL " + json.dumps(dict(
                step=step, wall_seconds=elapsed, bpb=val_bpb,
                rank0_utf8_bytes=sum(dataloader_state_dict["bytes_consumed"].values()) if use_mixture else None,
                resume_from_step=args.resume_from_step)))
        if val_bpb < min_val_bpb:
            min_val_bpb = val_bpb
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "val/bpb": val_bpb,
        })
        model.train()

    # once in a while: estimate the CORE metric (all ranks participate)
    # use the original uncompiled model because the inputs keep changing shape
    # disable FP8 for evaluation to use BF16 for more consistent/accurate results
    results = {}
    if args.core_metric_every > 0 and (last_step or (step > 0 and step % args.core_metric_every == 0)):
        model.eval()
        with disable_fp8(orig_model):
            results = evaluate_core(orig_model, tokenizer, device, max_per_task=args.core_metric_max_per_task)
        print0(f"Step {step:05d} | CORE metric: {results['core_metric']:.4f}")
        wandb_run.log({
            "step": step,
            "total_training_flops": flops_so_far,
            "core_metric": results["core_metric"],
            "centered_results": results["centered_results"],
        })
        model.train()

    # once in a while: sample from the model (only on master process)
    # use the original uncompiled model because the inputs keep changing shape
    if args.sample_every > 0 and master_process and (last_step or (step > 0 and step % args.sample_every == 0)):
        model.eval()
        prompts = [
            "The capital of France is",
            "The chemical symbol of gold is",
            "If yesterday was Friday, then tomorrow will be",
            "The opposite of hot is",
            "The planets of the solar system are:",
            "My favorite color is",
            "If 5*x + 3 = 13, then x is",
        ]
        engine = Engine(orig_model, tokenizer) # use orig_model to avoid recompilation
        for prompt in prompts:
            tokens = tokenizer(prompt, prepend="<|bos|>")
            with disable_fp8(orig_model):
                sample, _ = engine.generate_batch(tokens, num_samples=1, max_tokens=16, temperature=0)
            print0(tokenizer.decode(sample[0]))
        model.train()

    # save checkpoint: at the end of the run, or every save_every steps, except at the first step or the resume step
    save_final = last_step and (not args.mixture_single_pass or step != args.resume_from_step)
    if save_final or (step > 0 and step != args.resume_from_step and args.save_every > 0 and step % args.save_every == 0):
        if doclog is not None:
            doclog.flush()
        loader_checkpoint = finite_loader.state_dict() if args.mixture_single_pass else dataloader_state_dict
        save_checkpoint(
            checkpoint_dir,
            step,
            orig_model.state_dict(), # model parameters
            optimizer.state_dict(), # optimizer state
            { # metadata saved as json
                "step": step,
                "val_bpb": val_bpb, # loss at last step
                "model_config": model_config_kwargs,
                "user_config": user_config, # inputs to the training script
                "device_batch_size": args.device_batch_size,
                "max_seq_len": args.max_seq_len,
                "total_batch_size": total_batch_size,
                "dataloader_state_dict": loader_checkpoint,
                "loop_state": { # all loop state (other than step) so that we can resume training
                    "min_val_bpb": min_val_bpb,
                    "smooth_train_loss": smooth_train_loss,
                    "total_training_time": total_training_time,
                    **({"profile_wall_seconds": profile_wall_offset + time.monotonic() - process_started}
                       if args.profile_updates else {}),
                    **({"input_bytes": input_bytes.item()} if input_bytes is not None else {}),
                },
            },
            rank=ddp_rank,
        )
        from nanochat.autoresume import save_loader_state, mark_complete, prune
        if use_mixture:
            save_loader_state(checkpoint_dir, step, ddp_rank, loader_checkpoint)
        if is_ddp_initialized():
            dist.barrier()  # every rank has finished writing before the step is declared usable
        if master_process:
            mark_complete(checkpoint_dir, step)
            _removed = prune(checkpoint_dir, keep=args.keep_checkpoints)
            if _removed:
                print0(f"Checkpoint {step} complete; pruned {len(_removed)} files of older checkpoints")
        if is_ddp_initialized():
            dist.barrier()

    if args.debug_crash_at_step > 0 and step == args.debug_crash_at_step and step != args.resume_from_step and not last_step:
        print0(f"DEBUG: simulating a preemption at step {step}")
        os._exit(3)

    # termination conditions (TODO: possibly also add loss explosions etc.)
    if last_step:
        break

    # -------------------------------------------------------------------------
    # single training step
    # evaluate the gradient
    synchronize()
    if args.profile_updates and device_type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if args.profile_updates and use_mixture:
        profile_bytes_before = sum(dataloader_state_dict["bytes_consumed"].values())
    t0 = time.time()
    if args.input_merge_tree and args.mixture_single_pass:
        # Couple sampled descendants to the update and rank across preemption.
        torch.manual_seed(args.init_seed + step * ddp_world_size + ddp_rank)
    if args.mixture_single_pass:
        batches = [finite_loader.batch() for _ in range(grad_accum_steps)]
        valid = torch.tensor(sum(n for _, _, n in batches), device=device)
        if ddp:
            dist.all_reduce(valid, op=dist.ReduceOp.SUM)
        global_valid = valid.item()
        if global_valid == 0:
            if args.fixed_steps:
                raise RuntimeError(f"Single-pass loader exhausted at step {step} before the {args.fixed_steps}-step budget")
            raise RuntimeError("Single-pass loader exhausted before reaching its byte budget")
        train_loss = torch.zeros((), device=device)
    for micro_step in range(grad_accum_steps):
        if args.mixture_single_pass:
            x, y, _ = batches[micro_step]
            loss = model(x.to(device), y.to(device), loss_reduction="sum")
            train_loss += loss.detach()
            # Distributed MuonAdamW averages gradients across ranks.
            loss = loss * (ddp_world_size / global_valid)
        else:
            if input_bytes is not None:
                input_bytes.add_(token_bytes[x].sum())
            loss = model(x, y)
            train_loss = loss.detach() # for logging
            loss = loss / grad_accum_steps # each .backward() is a grad sum => normalize loss here
        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()
        if not args.mixture_single_pass:
            x, y, dataloader_state_dict = next(train_loader) # prefetch the next batch while the GPU is busy with forward/backward
    # step the optimizer
    lrm = get_lr_multiplier(step)
    muon_momentum = get_muon_momentum(step)
    muon_weight_decay = get_weight_decay(step)
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] * lrm
        if group['kind'] == 'muon':
            group["momentum"] = muon_momentum
            group["weight_decay"] = muon_weight_decay
    if scaler is not None:
        scaler.unscale_(optimizer)
        # In distributed training, all ranks must agree on whether to skip the step.
        # Each rank may independently encounter inf/nan gradients, so we all-reduce
        # the found_inf flag (MAX = if any rank found inf, all ranks skip).
        if is_ddp_initialized():
            for v in scaler._found_inf_per_device(optimizer).values():
                dist.all_reduce(v, op=dist.ReduceOp.MAX)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    model.zero_grad(set_to_none=True)
    if args.mixture_single_pass:
        if ddp:
            dist.all_reduce(train_loss, op=dist.ReduceOp.SUM)
        train_loss_f = train_loss.item() / global_valid
        dataloader_state_dict = finite_loader.stats()
    else:
        train_loss_f = train_loss.item() # .item() is a CPU-GPU sync point
    if use_mixture:
        bytes_t = torch.tensor(sum(dataloader_state_dict["bytes_consumed"].values()), device=device)
        if is_ddp_initialized():
            dist.all_reduce(bytes_t, op=dist.ReduceOp.SUM)
        byte_frac = bytes_t.item() / byte_budget
        if args.fixed_steps > 0:
            byte_frac = (step + 1) / args.fixed_steps  # schedules and the stop condition follow step progress
    synchronize()
    t1 = time.time()
    dt = t1 - t0
    if args.profile_updates and master_process:
        peak = torch.cuda.max_memory_allocated(device) if device_type == "cuda" else None
        raw_bytes = sum(dataloader_state_dict["bytes_consumed"].values()) - profile_bytes_before if use_mixture else None
        print0("PROFILE " + json.dumps(dict(step=step, seconds=dt, rank0_utf8_bytes=raw_bytes, rank0_peak_bytes=peak)))
    # -------------------------------------------------------------------------

    # logging (CPU action only)
    ema_beta = 0.9 # EMA decay factor for some smoothing just for nicer logging
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f # EMA the training loss
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta**(step + 1)) # debias the EMA
    pct_done = 100 * byte_frac if use_mixture else 100 * step / num_iterations
    tok_per_sec = int(total_batch_size / dt)
    flops_per_sec = num_flops_per_token * total_batch_size / dt
    mfu = 100 * flops_per_sec / (gpu_peak_flops * ddp_world_size)
    if step > 10:
        total_training_time += dt # only count the time after the first 10 steps
    # Calculate ETA based on average time per step (excluding first 10 steps)
    steps_done = step - 10
    if steps_done > 0:
        avg_time_per_step = total_training_time / steps_done
        remaining_steps = max(0, num_iterations - step)
        eta_seconds = remaining_steps * avg_time_per_step
        eta_str = f" | eta: {eta_seconds/60:.1f}m"
    else:
        eta_str = ""
    if use_mixture:
        epoch = "epochs " + ",".join(f"{l[:3]}={e}" for l, e in dataloader_state_dict["epochs"].items())
    else:
        epoch = f"{dataloader_state_dict['epoch']} pq: {dataloader_state_dict['pq_idx']} rg: {dataloader_state_dict['rg_idx']}"
    print0(f"step {step:05d}/{num_iterations:05d} ({pct_done:.2f}%) | loss: {debiased_smooth_loss:.6f} | lrm: {lrm:.2f} | dt: {dt * 1000:.2f}ms | tok/sec: {tok_per_sec:,} | bf16_mfu: {mfu:.2f} | epoch: {epoch} | total time: {total_training_time/60:.2f}m{eta_str}")
    if step % 100 == 0:
        log_data = {
            "step": step,
            "total_training_flops": flops_so_far,
            "total_training_time": total_training_time,
            "train/loss": debiased_smooth_loss,
            "train/lrm": lrm,
            "train/dt": dt,
            "train/tok_per_sec": tok_per_sec,
            "train/mfu": mfu,
            "train/epoch": epoch,
        }
        if use_mixture:
            log_data["train/bytes_frac"] = byte_frac
            log_data.update({f"train/tokens_rank0/{l}": n for l, n in dataloader_state_dict["tokens_consumed"].items()})
        wandb_run.log(log_data)

    if use_mixture and step % args.budget_log_every == 0:
        budget_log, budget_line = budget_report(dataloader_state_dict)
        print0(f"step {step:05d} {budget_line}")
        wandb_run.log({"step": step, **budget_log})

    # state update
    first_step_of_run = (step == 0) or (resuming and step == args.resume_from_step)
    step += 1

    # The garbage collector is sadly a little bit overactive and for some poorly understood reason,
    # it spends ~500ms scanning for cycles quite frequently, just to end up cleaning up very few tiny objects each time.
    # So we manually manage and help it out here
    if first_step_of_run:
        gc.collect() # manually collect a lot of garbage from setup
        gc.freeze() # immediately freeze all currently surviving objects and exclude them from GC
        gc.disable() # nuclear intervention here: disable GC entirely except:
    elif step % 5000 == 0: # every 5000 steps...
        gc.collect() # manually collect, just to be safe for very, very long runs

# print a few more stats
print0(f"Peak memory usage: {get_max_memory() / 1024 / 1024:.2f}MiB")
print0(f"Total training time: {total_training_time/60:.2f}m")
if val_bpb is not None:
    print0(f"Minimum validation bpb: {min_val_bpb:.6f}")

# cleanup
if doclog is not None:
    doclog.close()
if use_mixture:
    budget_log, budget_line = budget_report(dataloader_state_dict)
    print0(f"Final {budget_line}")
    wandb_run.log({"step": step, **budget_log})
if use_mixture and master_process:
    unit = "update" if args.fixed_steps > 0 else "byte"
    print0(f"Final: {step:,} steps, {byte_frac*100:.1f}% of {unit} budget, tokens (rank 0) per language: {dataloader_state_dict['tokens_consumed']}")
wandb_run.finish() # wandb run finish
compute_cleanup()
