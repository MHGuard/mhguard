"""Embedding-space corruption producing pseudo-anomalous features.

Pure tensor ops only (no nn.Module, no autograd graph requirements, no API
calls). All functions take an explicit ``seed`` and are fully reproducible:
same seed -> bit-identical output (given identical inputs and device).
"""
from __future__ import annotations

import torch

from mhguard.common import role_stage_group_mean

_EPS = 1e-8


def _per_node_group_centroid(
    x: torch.Tensor, roles: torch.Tensor, stages: torch.Tensor
) -> torch.Tensor:
    """Per-node (role, stage) centroid with role-only backoff.

    Thin alias over the shared `role_stage_group_mean` helper (same backoff
    rule as `RoleStageGlobalContext` in encoder.py).
    """
    return role_stage_group_mean(x, roles, stages)


def blindguard_directional(
    x: torch.Tensor, alpha: float, seed: int
) -> torch.Tensor:
    """BlindGuard-style corruption: random directional drift.

    x_corrupted = x + alpha * ||x||_2 * (eps / ||eps||_2), eps ~ N(0, I).
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    eps = torch.randn(x.shape, generator=gen).to(x.device, x.dtype)
    eps_unit = eps / (eps.norm(dim=-1, keepdim=True) + _EPS)
    x_norm = x.norm(dim=-1, keepdim=True)
    return x + alpha * x_norm * eps_unit


def _step_scale(
    x: torch.Tensor, mu: torch.Tensor, magnitude: str
) -> torch.Tensor:
    """Displacement length scale per node.

    magnitude='norm' (default): alpha * ||x||_2, the BlindGuard scale. Keeps
        pseudo-anomalies clearly out-of-distribution even when role clusters
        are tight (||x - mu|| can be ~1% of ||x|| for well-separated roles,
        which makes 'residual' corruption nearly a no-op and collapses the
        contrastive task — observed empirically on synthetic data:
        pseudo-corruption AUROC ~= 0.5).
    magnitude='residual': alpha * ||x - mu||_2, proportional to within-role
        spread. Kept as an ablation (produces much harder / weaker negatives).
    """
    if magnitude == "norm":
        return x.norm(dim=-1, keepdim=True)
    if magnitude == "residual":
        return (x - mu).norm(dim=-1, keepdim=True)
    raise ValueError(f"unknown corruption magnitude: {magnitude}")


def _radial_step(
    x: torch.Tensor, mu: torch.Tensor, alpha: float, magnitude: str = "norm"
) -> torch.Tensor:
    diff = x - mu
    diff_norm = diff.norm(dim=-1, keepdim=True)
    unit = diff / (diff_norm + _EPS)
    return x + alpha * _step_scale(x, mu, magnitude) * unit


def _orthogonal_step(
    x: torch.Tensor,
    mu: torch.Tensor,
    alpha: float,
    eps: torch.Tensor,
    magnitude: str = "norm",
) -> torch.Tensor:
    diff = x - mu
    diff_norm = diff.norm(dim=-1, keepdim=True)
    diff_unit = diff / (diff_norm + _EPS)
    # project out the mu-direction component from eps
    proj = (eps * diff_unit).sum(dim=-1, keepdim=True) * diff_unit
    eps_perp = eps - proj
    eps_perp_unit = eps_perp / (eps_perp.norm(dim=-1, keepdim=True) + _EPS)
    return x + alpha * _step_scale(x, mu, magnitude) * eps_perp_unit


def role_conditioned(
    x: torch.Tensor,
    roles: torch.Tensor,
    stages: torch.Tensor,
    alpha: float,
    mode: str,
    seed: int,
    magnitude: str = "norm",
) -> torch.Tensor:
    """Role-conditioned corruption using batch (role, stage) centroids.

    Direction is role-conditioned; displacement length is
    alpha * scale(magnitude) — see `_step_scale` ('norm' = BlindGuard
    ||x||_2 scale, default; 'residual' = ||x - mu||_2, ablation-only).

    mode='radial':     push node away from its (role,stage) centroid along
                        the (x_i - mu_i) direction. Leaves the role manifold
                        radially (should increase distance-to-centroid).
    mode='orthogonal':  drift with a random direction whose component along
                        (x_i - mu_i) has been projected out. Role-preserving
                        drift (moves off-shell in directions the role
                        residual does not span).
    mode='mixed':       each node independently gets 'radial' or
                        'orthogonal' with probability 0.5 (seeded).
    """
    if mode not in {"radial", "orthogonal", "mixed"}:
        raise ValueError(f"unknown corruption mode: {mode}")

    mu = _per_node_group_centroid(x, roles, stages)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if mode == "radial":
        return _radial_step(x, mu, alpha, magnitude)

    eps = torch.randn(x.shape, generator=gen).to(x.device, x.dtype)
    if mode == "orthogonal":
        return _orthogonal_step(x, mu, alpha, eps, magnitude)

    # mixed: 50/50 per node
    coin = torch.rand(x.shape[0], generator=gen).to(x.device) < 0.5
    radial_out = _radial_step(x, mu, alpha, magnitude)
    orth_out = _orthogonal_step(x, mu, alpha, eps, magnitude)
    return torch.where(coin.unsqueeze(1), radial_out, orth_out)
