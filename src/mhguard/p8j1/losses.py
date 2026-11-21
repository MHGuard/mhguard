# Paper map (MH-Guard): Section 4.3, Eq. (6) -- supervised contrastive loss with the role as the class.
"""P8J1 objectives (formula §6): strict role/pseudo-class SupCon, paired-rank repulsion, geometry.

L_SC   = strict SupCon (same public role AND same pseudo class, self excluded, no fallback; anchors
         without a positive are excluded from the mean; all excluded -> optimizer update skipped).
L_rank = mean over corrupted i of w_i * max(0, margin - d(z'_i, stopgrad(z_i))), d = (1 - cos)/2,
         w_i = .35 for weak recipes (PAIR / CONTEXT / GROUP) else 1 -- confidence applies HERE only.
L_geo  = mean over same-role clean i != j of (d(z_i, z_j) - d(u_i, u_j))^2, u = unit mean of frozen input.
L0 = L_SC(z);  L1 = L_SC(z) + .5 L_rank(z);  L2 = L_SC(P(z)) + .5 L_rank(z) + .1 L_geo(z).
SupCon input = original clean graph's scorable actors + the corrupted graph's target actors only
(unchanged actors of a corrupted graph are never reused as clean positives).
v6 (user 2026-09-17, record §19): corrupted targets are NEGATIVES ONLY (corrupt_positives NONE) — each carries its own
pseudo label, has no positive set, is excluded as an anchor and stays in every clean anchor's denominator; the v5 pseudo
class (CLASS) pulled the corrupted twins into their clean role cluster and cancelled the rank repulsion.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn.functional as F

from mhguard.data_pipeline.corruption_supcon import supcon_with_accounting

from .cells import WEAK_NEGATIVE_CONFIDENCE, CellConfig
from .corruption import CorruptionRecord
from .model import ModelOutput


def half_cos_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (1.0 - (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(dim=-1)) / 2.0


def euclid_unit_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """||â - b̂|| = 2 sqrt(half_cos): its gradient w.r.t. the pre-normalisation vector has constant magnitude (≈ 1/||g||)
    instead of the half-cosine's sin θ factor, so a corrupted copy that starts on top of its clean twin is still pushed."""
    diff = F.normalize(a, dim=-1) - F.normalize(b, dim=-1)
    return torch.sqrt((diff * diff).sum(dim=-1) + 1e-12)


def paired_rank(z_corrupt: torch.Tensor, z_clean_detached: torch.Tensor, w: torch.Tensor, margin: float, distance: str = "HALF_COS") -> Tuple[torch.Tensor, int]:
    if z_corrupt.shape[0] == 0:
        return z_corrupt.new_tensor(0.0), 0
    if distance == "HALF_COS":
        d = half_cos_distance(z_corrupt, z_clean_detached); m = margin
    elif distance == "EUCLID":
        d = euclid_unit_distance(z_corrupt, z_clean_detached); m = 2.0 * (margin ** 0.5)      # same geometric margin, expressed as a chord
    else:
        raise ValueError(f"unknown rank distance {distance!r}")
    return (w * torch.clamp(m - d, min=0.0)).mean(), int(z_corrupt.shape[0])


def geometry(z: torch.Tensor, u: torch.Tensor, roles: torch.Tensor, scope: str = "SAME_ROLE") -> Tuple[torch.Tensor, int]:
    """(d_z - d_u)^2 over clean pairs: SAME_ROLE (L2 geometry term, ratified) or ALL_PAIRS (refinement-study preservation term:
    every clean pair keeps its frozen-input distance, so directions the corruption never exercised are not compressed)."""
    n = z.shape[0]
    if n < 2:
        return z.new_tensor(0.0), 0
    zn, un = F.normalize(z, dim=-1), F.normalize(u, dim=-1)
    dz = (1.0 - zn @ zn.t()) / 2.0
    du = (1.0 - un @ un.t()) / 2.0
    off = ~torch.eye(n, dtype=torch.bool, device=z.device)
    same = off if scope == "ALL_PAIRS" else ((roles.unsqueeze(0) == roles.unsqueeze(1)) & off)
    if not bool(same.any()):
        return z.new_tensor(0.0), 0
    return ((dz - du) ** 2)[same].mean(), int(same.sum())


@dataclass
class BatchItem:
    clean: ModelOutput
    corrupt: ModelOutput
    record: CorruptionRecord
    roles: torch.Tensor          # [N] public role index


def p8j1_loss(cfg: CellConfig, items: Sequence[BatchItem], tau: float, weak_confidence: float = WEAK_NEGATIVE_CONFIDENCE) -> Tuple[torch.Tensor, Dict[str, float]]:
    v_clean, r_clean, z_clean, u_clean = [], [], [], []
    v_corr, r_corr, z_corr, z_ref, w = [], [], [], [], []
    n_targets = n_noop = 0
    for it in items:
        sc = it.clean.scorable
        rep_clean = it.clean.p if cfg.objective == "L2" else it.clean.z
        v_clean.append(rep_clean[sc])
        r_clean.append(it.roles[sc])
        z_clean.append(it.clean.z[sc])
        u_clean.append(it.clean.u[sc])
        if it.record.no_op or not it.record.targets:
            n_noop += 1
            continue
        tm = torch.zeros_like(sc)
        tm[list(it.record.targets)] = True
        tm = tm & it.corrupt.scorable
        rep_corr = it.corrupt.p if cfg.objective == "L2" else it.corrupt.z
        v_corr.append(rep_corr[tm])
        r_corr.append(it.roles[tm])
        z_corr.append(it.corrupt.z[tm])
        z_ref.append(it.clean.z[tm].detach())
        w.append(torch.full((int(tm.sum()),), float(weak_confidence) if it.record.weak else 1.0, device=sc.device))
        n_targets += int(tm.sum())
    vc = torch.cat(v_clean)
    rc = torch.cat(r_clean)
    if v_corr:
        vk, rk = torch.cat(v_corr), torch.cat(r_corr)
    else:
        vk, rk = vc[:0], rc[:0]
    v = torch.cat([vc, vk])
    if cfg.corrupt_positives == "NONE":       # study option: every corrupted target is its own pseudo class -> no positives, anchor excluded, negative for the clean anchors
        pk = torch.arange(1, vk.shape[0] + 1, dtype=torch.long, device=v.device)
    else:
        pk = torch.ones(vk.shape[0], dtype=torch.long, device=v.device)
    pseudo = torch.cat([torch.zeros(vc.shape[0], dtype=torch.long, device=v.device), pk])
    roles = torch.cat([rc, rk])
    l_sc, acc = supcon_with_accounting(v, pseudo, roles, temperature=tau)
    report: Dict[str, float] = {"supcon": float(l_sc.detach()), **{k: float(x) for k, x in acc.items()},
                                "n_corrupted_targets": n_targets, "n_noop_copies": n_noop}
    loss = cfg.sup_weight * l_sc if cfg.sup_weight != 1.0 else l_sc
    rank_w = (cfg.rank_weight if cfg.objective in ("L1", "L2") else 0.0) + cfg.neg_weight     # refinement study: neg_weight adds the twin hinge to any objective
    if rank_w > 0:
        zk = torch.cat(z_corr) if z_corr else vc[:0]
        zr = torch.cat(z_ref) if z_ref else vc[:0]
        ww = torch.cat(w) if w else vc.new_zeros(0)
        l_rank, n_rank = paired_rank(zk, zr, ww, cfg.rank_margin, cfg.rank_distance)
        loss = loss + rank_w * l_rank
        report.update(rank=float(l_rank.detach()), n_rank_terms=n_rank, rank_weight_effective=rank_w)
    if cfg.objective == "L2":
        l_geo, n_geo = geometry(torch.cat(z_clean), torch.cat(u_clean), rc)
        loss = loss + cfg.geometry_weight * l_geo
        report.update(geometry=float(l_geo.detach()), n_geometry_pairs=n_geo)
    if cfg.preserve_weight > 0:
        l_pres, n_pres = geometry(torch.cat(z_clean), torch.cat(u_clean), rc, scope=cfg.preserve_scope)
        loss = loss + cfg.preserve_weight * l_pres
        report.update(preserve=float(l_pres.detach()), n_preserve_pairs=n_pres)
    report["total"] = float(loss.detach())
    report["skip_update"] = acc["n_contributing"] == 0
    return loss, report
