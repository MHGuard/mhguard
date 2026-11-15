"""Shared pure-tensor helpers used by encoder, corruption, loss, and score.

No API calls, no nn.Module state -- differentiable plain tensor ops.
"""
from __future__ import annotations

import torch


def role_stage_group_mean(
    x: torch.Tensor, roles: torch.Tensor, stages: torch.Tensor
) -> torch.Tensor:
    """Per-node mean over its (role, stage) group, with role-only backoff.

    For each node i, average x_k over all k with role_k == role_i AND
    stage_k == stage_i (including i itself). Backoff: if that group is a
    singleton (only i itself), fall back to the role-only mean (over all k
    with role_k == role_i, regardless of stage). This avoids the
    role-stage context degenerating to h_self for rare (role, stage)
    combinations.

    Args:
        x: [N, D]
        roles: [N] long
        stages: [N] long

    Returns:
        [N, D] per-node group mean.
    """
    same_role = roles.unsqueeze(0) == roles.unsqueeze(1)
    same_stage = stages.unsqueeze(0) == stages.unsqueeze(1)
    same_role_stage = same_role & same_stage

    group_sizes = same_role_stage.sum(dim=1)
    role_only_sizes = same_role.sum(dim=1)

    role_stage_sum = same_role_stage.float() @ x
    role_only_sum = same_role.float() @ x

    role_stage_mean = role_stage_sum / group_sizes.clamp(min=1).unsqueeze(1).float()
    role_only_mean = role_only_sum / role_only_sizes.clamp(min=1).unsqueeze(1).float()

    is_singleton = (group_sizes <= 1).unsqueeze(1)
    return torch.where(is_singleton, role_only_mean, role_stage_mean)
