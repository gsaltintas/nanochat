"""Stochastic input embedding composition over a BPE tree."""

import json

import torch


def read_tree(path, vocab_size):
    with open(path) as f:
        children = json.load(f)
    if len(children) != vocab_size:
        raise ValueError("merge tree must cover every token ID")
    descendants = []
    bounds, candidates = [], []
    for token, pair in enumerate(children):
        if pair is None:
            bounds.append((len(candidates), len(candidates), len(candidates)))
            descendants.append((token,))
            continue
        left, right = pair
        if not (0 <= left < token and 0 <= right < token):
            raise ValueError(f"invalid merge children for token {token}")
        start = len(candidates)
        candidates.extend(descendants[left])
        middle = len(candidates)
        candidates.extend(descendants[right])
        bounds.append((start, middle, len(candidates)))
        descendants.append((token, *descendants[left], *descendants[right]))
    if not candidates:
        raise ValueError("expected a BPE vocabulary with merges")
    # The last entry is a safe gather index for atomic tokens.
    candidates.append(0)
    return torch.tensor(bounds), torch.tensor(candidates)


def merge_embedding(indices, embedding, bounds, candidates, random):
    """With probability 1/2, use half the parent and a quarter from each subtree."""
    start, middle, end = bounds[indices].unbind(dim=-1)
    left_draw, right_draw, mix_draw = random.unbind(dim=-1)
    left = start + (left_draw * (middle - start)).long()
    right = middle + (right_draw * (end - middle)).long()
    rows = torch.stack((indices, candidates[left], candidates[right]), dim=-1)
    canonical, a, b = embedding(rows).unbind(dim=-2)
    mixed = canonical * 0.5 + (a + b) * 0.25
    return torch.where(((end > start) & (mix_draw < 0.5))[..., None], mixed, canonical)
