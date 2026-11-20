"""Check moment preservation and newly allocated rows across vocabulary expansion."""
import copy
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nanochat.curriculum_optim import import_optimizer


class Model(torch.nn.Module):
    def __init__(self, rows):
        super().__init__()
        self.transformer = torch.nn.ModuleDict({"wte": torch.nn.Embedding(rows, 4)})
        self.lm_head = torch.nn.Linear(4, rows, bias=False)
        self.trunk = torch.nn.Linear(4, 4, bias=False)


@pytest.mark.parametrize("new_rows,new_vocab", [(320, 300), (384, 330)])
def test_preserves_old_moments_and_zeros_new_rows(new_rows, new_vocab):
    old = Model(320)
    old_opt = torch.optim.AdamW(old.parameters(), lr=0.01)
    for p in old.parameters():
        p.grad = torch.ones_like(p)
    old_opt.step()
    saved = copy.deepcopy(old_opt.state_dict())
    new = Model(new_rows)
    new_opt = torch.optim.AdamW(new.parameters(), lr=0.02)
    import_optimizer(new_opt, new, saved, 257, new_vocab)
    for (name, before), (_, after) in zip(old.named_parameters(), new.named_parameters()):
        assert new_opt.state[after]["step"] == old_opt.state[before]["step"]
        for key in ("exp_avg", "exp_avg_sq"):
            actual, expected = new_opt.state[after][key], old_opt.state[before][key]
            if name == "trunk.weight":
                assert torch.equal(actual, expected)
            else:
                assert actual.shape == after.shape
                assert torch.equal(actual[:257], expected[:257])
                assert actual[257:].count_nonzero() == 0
    assert new_opt.param_groups[0]["lr"] == 0.02
    for param in new.parameters():
        param.grad = torch.ones_like(param)
    new_opt.step()
    assert all(torch.isfinite(p).all() for p in new.parameters())
    assert saved["state"][0]["exp_avg"][257:].count_nonzero() > 0
