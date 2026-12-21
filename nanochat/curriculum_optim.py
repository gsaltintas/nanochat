"""Transfer optimizer moments across a vocabulary resize, including row shards."""
import copy

import torch
import torch.distributed as dist


def import_optimizer(optimizer, model, saved, old_vocab, new_vocab):
    """Keep old rows/moments and counters; zero new rows. Preserve current group settings.

    Muon stores stacked trunk buffers on the first parameter of each shape group;
    those groups do not change during vocabulary expansion. AdamW token matrices
    have per-parameter moments and a shared scalar step, retained for new rows too.
    """
    state = copy.deepcopy(saved)
    current = optimizer.state_dict()
    if len(state["param_groups"]) != len(current["param_groups"]):
        raise ValueError("optimizer group layout changed")
    names = {id(p): n for n, p in model.named_parameters()}
    head_positions = getattr(model, "head_token_positions", None)
    if head_positions is not None:
        head_positions = head_positions.cpu()
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    for old_group, current_group, live in zip(state["param_groups"], current["param_groups"], optimizer.param_groups):
        if len(old_group["params"]) != len(current_group["params"]):
            raise ValueError("optimizer parameter layout changed")
        for old_id, new_id, param in zip(old_group["params"], current_group["params"], live["params"]):
            if old_id != new_id:
                raise ValueError("optimizer parameter ids changed")
            name = names[id(param)]
            token_matrix = name in ("transformer.wte.weight", "lm_head.weight") or name.startswith("value_embeds.")
            if token_matrix:
                for key, value in state["state"].get(old_id, {}).items():
                    if torch.is_tensor(value) and value.ndim == param.ndim:
                        if value.shape[1:] != param.shape[1:]:
                            raise ValueError(f"optimizer shape mismatch for {name}/{key}")
                        sharded = world > 1 and param.numel() >= 1024
                        if sharded:
                            # Vocabulary growth changes row ownership. Reassemble the old
                            # global moments before partitioning at the new boundaries.
                            local = value.to(param.device).contiguous()
                            shards = [torch.empty_like(local) for _ in range(world)]
                            dist.all_gather(shards, local)
                            value = torch.cat(shards).cpu()
                            del local, shards
                        block = value.new_zeros(param.shape)
                        keep = min(old_vocab, new_vocab)
                        if name == "lm_head.weight" and head_positions is not None:
                            block[head_positions[:keep]] = value[:keep]
                        else:
                            block[:keep] = value[:keep]
                        if sharded:
                            if param.shape[0] % world:
                                raise ValueError("new vocabulary rows must divide world size")
                            block = block.chunk(world)[rank].clone()
                        state["state"][old_id][key] = block
        old_group.update({k: v for k, v in current_group.items() if k != "params"})
    optimizer.load_state_dict(state)
