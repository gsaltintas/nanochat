"""Two-level softmax with contiguous output rows and target-only tail projections."""

import json
import math

import torch
import torch.nn.functional as F


def read_layout(path, vocab_size):
    with open(path) as f:
        layout = json.load(f)
    order, sizes = layout["token_ids"], tuple(layout["sizes"])
    if (len(sizes) < 2 or min(sizes) < 1 or sum(sizes) != vocab_size
            or sorted(order) != list(range(vocab_size))):
        raise ValueError("head layout must partition every tokenizer ID into a shortlist and tails")
    return torch.tensor(order, dtype=torch.long), sizes


def pack_output_weight(weight, order, sizes, padded_rows):
    vocab_size = len(order)
    packed = weight.new_zeros((padded_rows, weight.size(1)))
    packed[:vocab_size] = weight[order.to(weight.device)]
    # Start each router with the mean of its members. The root also adds
    # log(group size) so uniform logits still imply uniform token probabilities.
    for i, tail in enumerate(packed[:vocab_size].split(sizes)[1:]):
        packed[vocab_size + i] = tail.mean(dim=0)
    return packed


def capped_logits(x, weight):
    logits = F.linear(x, weight.to(x.dtype)).float()
    return 15 * torch.tanh(logits / 15)


@torch.compiler.disable
def hierarchical_output(x, weight, positions, sizes, targets=None, reduction="mean"):
    """Return canonical-ID log probabilities or exact NLL under the two-level model."""
    shortlist_size, *tails = sizes
    vocab_size = sum(sizes)
    splits = (*sizes, len(tails), weight.size(0) - vocab_size - len(tails))
    shortlist, *tail_weights, routers, _ = weight.split(splits)
    flat = x.flatten(0, -2)
    priors = flat.new_tensor([math.log(size) for size in tails], dtype=torch.float32)
    root = torch.cat((capped_logits(flat, shortlist), capped_logits(flat, routers) + priors), dim=-1)

    if targets is None:
        root = F.log_softmax(root, dim=-1)
        packed = [root[:, :shortlist_size]]
        for i, tail in enumerate(tail_weights):
            packed.append(root[:, shortlist_size + i, None] + F.log_softmax(capped_logits(flat, tail), dim=-1))
        return torch.cat(packed, dim=-1)[:, positions].reshape(*x.shape[:-1], vocab_size)

    targets = targets.flatten()
    ignored = targets == -1
    packed_ids = positions.index_select(0, targets.masked_fill(ignored, 0))
    offsets = [shortlist_size]
    for size in tails:
        offsets.append(offsets[-1] + size)
    groups = torch.bucketize(packed_ids, packed_ids.new_tensor(offsets[:-1]), right=True)
    route = torch.where(groups == 0, packed_ids, shortlist_size + groups - 1).masked_fill(ignored, -1)
    nll = F.cross_entropy(root, route, ignore_index=-1, reduction="none")

    # A single synchronization yields the sizes of all routed batches.
    # Sorting lets each tail consume one contiguous slice of the position list.
    groups = groups.masked_fill(ignored, 0)
    sorted_groups, permutation = groups.sort()
    counts = (torch.searchsorted(sorted_groups, torch.arange(1, len(sizes), device=x.device))
              .tolist())
    stops = counts[1:] + [targets.numel()]
    active_positions, tail_losses = [], []
    for i, (start, stop, tail) in enumerate(zip(counts, stops, tail_weights)):
        if start == stop:
            continue
        rows = permutation[start:stop]
        logits = capped_logits(flat.index_select(0, rows), tail)
        labels = packed_ids.index_select(0, rows) - offsets[i]
        active_positions.append(rows)
        tail_losses.append(F.cross_entropy(logits, labels, reduction="none"))
    if active_positions:
        nll = nll.index_add(0, torch.cat(active_positions), torch.cat(tail_losses))
    if reduction == "none":
        return nll
    if reduction == "sum":
        return nll.sum()
    if reduction == "mean":
        return nll.sum() / (~ignored).sum()
    raise ValueError(f"invalid loss reduction: {reduction}")
