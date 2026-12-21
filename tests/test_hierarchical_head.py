import torch
import torch.nn.functional as F

from nanochat.hierarchical_head import hierarchical_output, pack_output_weight


def test_target_only_nll_matches_full_distribution_and_gradients():
    torch.manual_seed(7)
    sizes = (2, 3, 2, 1)
    order = torch.tensor([3, 7, 0, 4, 1, 2, 5, 6])
    positions = order.argsort()
    x = torch.randn(2, 3, 4, requires_grad=True)
    weight = torch.randn(12, 4, requires_grad=True)
    targets = torch.tensor([[2, -1, 3], [4, 5, 3]])  # the final group is absent
    full = hierarchical_output(x, weight, positions, sizes)
    torch.testing.assert_close(full.logsumexp(dim=-1), torch.zeros(2, 3))
    expected = F.nll_loss(full.flatten(0, 1), targets.flatten(), ignore_index=-1)
    actual = hierarchical_output(x, weight, positions, sizes, targets)
    torch.testing.assert_close(actual, expected)
    for sparse, dense in zip(torch.autograd.grad(actual, (x, weight)), torch.autograd.grad(expected, (x, weight))):
        torch.testing.assert_close(sparse, dense)


def test_uniform_rows_give_uniform_token_probabilities():
    order = torch.tensor([2, 0, 3, 1])
    sizes = (1, 2, 1)
    weight = pack_output_weight(torch.zeros(4, 3), order, sizes, padded_rows=8)
    logits = hierarchical_output(torch.zeros(1, 3), weight, order.argsort(), sizes)
    torch.testing.assert_close(logits.exp(), torch.full((1, 4), 0.25))
