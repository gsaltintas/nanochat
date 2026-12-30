import json

import torch

from nanochat.merge_embeddings import merge_embedding, read_tree


def test_descendants_are_sampled_and_receive_gradients(tmp_path):
    path = tmp_path / "tree.json"
    path.write_text(json.dumps([None, None, None, [0, 1], [3, 2]]))
    bounds, candidates = read_tree(path, 5)
    embed = torch.nn.Embedding.from_pretrained(torch.arange(5, dtype=torch.float32)[:, None], freeze=False)
    ids = torch.tensor([4, 4, 4, 4, 2])
    draws = torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.0, 0.0], [0.9, 0.0, 0.0],
                          [0.0, 0.0, 0.9], [0.0, 0.0, 0.0]])
    mixed = merge_embedding(ids, embed, bounds, candidates, draws)
    torch.testing.assert_close(mixed.flatten(), torch.tensor([3.25, 2.5, 2.75, 4.0, 2.0]))
    mixed.sum().backward()
    torch.testing.assert_close(embed.weight.grad.flatten(), torch.tensor([0.25, 0.25, 1.75, 0.25, 2.5]))
