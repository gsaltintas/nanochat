"""Check row ownership after expansion with real distributed collectives.

CPU: pytest tests/test_curriculum_optim_distributed.py
GPU: torchrun --standalone --nproc_per_node=2 tests/test_curriculum_optim_distributed.py
"""
import os
from pathlib import Path
import sys

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanochat.curriculum_optim import import_optimizer
from nanochat.optim import MuonAdamW


class Model(torch.nn.Module):
    def __init__(self, rows, device):
        super().__init__()
        self.transformer = torch.nn.ModuleDict({"wte": torch.nn.Embedding(rows, 4, device=device)})
        self.lm_head = torch.nn.Linear(4, rows, bias=False, device=device)
        self.trunk = torch.nn.Linear(4, 4, bias=False, device=device)


def check(rank, rendezvous, cuda=False):
    device = torch.device(f"cuda:{rank}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
        # Test the optimizer arithmetic/collectives without compilation latency.
        import nanochat.optim as optim_module
        optim_module.adamw_step_fused = optim_module.adamw_step_fused._torchdynamo_orig_callable
    dist.init_process_group("nccl" if cuda else "gloo", init_method=rendezvous, rank=rank, world_size=2)
    try:
        old = Model(320, device)
        opt = MuonAdamW([dict(params=list(old.parameters()), kind="adamw", lr=.01,
                             betas=(.9, .99), eps=1e-8, weight_decay=0.)])
        # Distinct per-row gradients expose misplaced shards at the new boundary.
        for param in old.parameters():
            param.grad = torch.arange(param.numel(), device=device, dtype=param.dtype).reshape(param.shape) + 1
        if cuda:
            opt.step()
        else:
            # Gloo lacks the asynchronous futures required by MuonAdamW.
            # Seed its row shards directly; exercise the optimizer steps on NCCL.
            for param in old.parameters():
                grad = param.grad.chunk(2)[rank] if param.numel() >= 1024 else param.grad
                opt.state[param].update(step=1, exp_avg=grad * .1, exp_avg_sq=grad.square() * .01)
        saved = opt.state_dict()
        new = Model(512, device)
        new_opt = MuonAdamW([dict(params=list(new.parameters()), kind="adamw", lr=.02,
                                 betas=(.9, .99), eps=1e-8, weight_decay=0.)])
        import_optimizer(new_opt, new, saved, 257, 500)
        for (name, before), (_, after) in zip(old.named_parameters(), new.named_parameters()):
            for key in ("exp_avg", "exp_avg_sq"):
                actual = new_opt.state[after][key]
                expected = opt.state[before][key]
                if name == "trunk.weight":
                    torch.testing.assert_close(actual, expected)
                else:
                    shards = [torch.empty_like(expected) for _ in range(2)]
                    dist.all_gather(shards, expected)
                    full = torch.zeros_like(after)
                    full[:257] = torch.cat(shards)[:257]
                    torch.testing.assert_close(actual, full.chunk(2)[rank])
            assert new_opt.state[after]["step"] == 1
        assert new_opt.param_groups[0]["lr"] == .02
        for param in new.parameters():
            param.grad = torch.ones_like(param)
        if cuda:
            new_opt.step()
        assert all(torch.isfinite(p).all() for p in new.parameters())
        print(f"rank {rank}: distributed expansion passed" + ("; next optimizer step passed" if cuda else ""), flush=True)
    finally:
        dist.destroy_process_group()


def test_distributed_resize(tmp_path):
    mp.spawn(check, args=(f"file://{tmp_path}/rendezvous", False), nprocs=2, join=True)


if __name__ == "__main__":
    check(int(os.environ["RANK"]), "env://", True)
