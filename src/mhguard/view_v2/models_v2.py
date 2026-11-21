# Paper map (MH-Guard): RelationFiLM = Eq. (3); BlindGuardPatchedPort and GSafeguardPaperPort = the baselines of Section 5.1 / Appendix D.
"""Model paths for the P5/7 row-3 wiring checks (real forward / loss / backward).

* G-Safeguard: the PINNED public ``MyGAT`` (revision 890c99f) imported read-only
  by absolute file path; the masked-mean bridge output ``edge_attr [E, D]`` is
  passed as ``[E, 1, D]`` so the pinned per-turn ``mean`` is the identity. Loss =
  node-wise BCE-with-logits over the observable mask. Truth enters only through
  ``gs_adapt_fit(view, truth_channel)`` (typed D_fit trainer boundary);
  ``gs_adapt_score(view)`` has no truth argument.
* BlindGuard: the PINNED project-patched ``GATSCL`` (type 0: self, incoming-
  neighbour with symmetric degree normalisation, global mean -> fc -> z; SupCon
  ``neg_all`` on the projection head, tau 0.3) imported read-only. Corruption =
  the patched native rule (min(3, N) actors, x + 0.8 ||x|| eps/||eps||).
* MH-Guard V2: source-bag model per the P8J1 architecture block (phi -> MEAN
  pooling of current/history/arc bags, relation message with R0 or R1 FiLM at
  identity init, self/out/in/global CONCAT, g_theta BASE h=256 z=128), loss L0 =
  strict same-role/same-pseudo-class SupCon (``supcon_with_accounting``), GAUSS
  corruption on the sources of one-to-three target actors.

Engineering only: no pilot state is reusable for P8; no truth other than a
synthetic fixture label ever reaches G here.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mhguard.data_pipeline.corruption_supcon import supcon_with_accounting  # import only (closure file untouched)

from .adapters import (GSGraphInput, GSHistoryBatchV2, MHGuardCheckpointInputV2, RoleRedactedView, adapt_gs_paper_marble_v2,
                       gs_bridge_masked_mean)
from .view_builder import AgentRoundGraphViewV2

PINNED_G_DIR = Path(os.environ.get("MHGUARD_PINNED_GSAFEGUARD_PI", str(Path(__file__).resolve().parents[3] / "G-safeguard" / "PI")))
PINNED_BG_DIR = Path(os.environ.get("MHGUARD_PINNED_BLINDGUARD_PI", str(Path(__file__).resolve().parents[3] / "BlindGuard" / "PI")))
FIT_PARTITIONS_ALLOWED = ("D_fit", "ENGINEERING_SYNTHETIC")
FORBIDDEN_LABEL_NAMES_IN_ENGINEERING = ("direct_compromise_label",)


def _import_pinned(dir_: Path, module_file: str, alias: str):
    """Import one pinned upstream file read-only under a unique module alias."""
    path = dir_ / module_file
    if not path.is_file():
        raise FileNotFoundError(f"pinned file missing: {path}")
    if alias in sys.modules:
        return sys.modules[alias]
    spec = importlib.util.spec_from_file_location(alias, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[alias] = mod
    prev = sys.dont_write_bytecode
    sys.dont_write_bytecode = True          # never write .pyc into the pinned checkout (its bytecode is tracked)
    try:
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    finally:
        sys.dont_write_bytecode = prev
    return mod


def load_pinned_gsafeguard_MyGAT():
    _import_pinned(PINNED_G_DIR, "gat_with_attr_conv.py", "gat_with_attr_conv")   # sibling name the pinned model.py imports
    return _import_pinned(PINNED_G_DIR, "model.py", "gsafeguard_pinned_model").MyGAT


def load_pinned_blindguard_GATSCL():
    return _import_pinned(PINNED_BG_DIR, "TAM.py", "blindguard_pinned_TAM").GATSCL


# ============================================================================ G-Safeguard
@dataclass(frozen=True)
class TruthChannel:
    """Evaluator/trainer-side labels, physically separate from the view."""
    view_id: str
    actor_ids: Tuple[str, ...]
    labels: torch.Tensor          # bool [N]
    label_name: str
    partition: str


def gs_adapt_score(view) -> GSHistoryBatchV2:
    return adapt_gs_paper_marble_v2(view)


def gs_adapt_fit(view, truth: TruthChannel) -> GSHistoryBatchV2:
    """Typed D_fit trainer boundary: the only place a label is joined to G's batch."""
    b = adapt_gs_paper_marble_v2(view)
    if truth.partition not in FIT_PARTITIONS_ALLOWED:
        raise PermissionError(f"G may fit only on {FIT_PARTITIONS_ALLOWED}, got {truth.partition!r}")
    if truth.view_id != b.view_id or tuple(truth.actor_ids) != tuple(b.actor_ids):
        raise ValueError("truth channel does not join this view (view_id/actor order mismatch)")
    if truth.labels.dtype != torch.bool or truth.labels.shape != b.node_mask.shape:
        raise ValueError("labels must be a bool [N] tensor aligned with the roster")
    if truth.partition == "ENGINEERING_SYNTHETIC" and truth.label_name in FORBIDDEN_LABEL_NAMES_IN_ENGINEERING:
        raise PermissionError("a synthetic fixture label must not be named like the real truth field")
    return replace(b, y_fit_only=truth.labels.clone())


class GSafeguardPaperPort(nn.Module):
    """Pinned MyGAT over the paper-semantics bridge input."""

    def __init__(self, dim: int = 384, hidden: int = 1024, heads: int = 8, layers: int = 2, dropout: float = 0.2,
                 edge_ablation: bool = False):
        super().__init__()
        MyGAT = load_pinned_gsafeguard_MyGAT()
        self.gat = MyGAT(dim, hidden, out_channels=1, heads=heads, num_layers=layers, edge_dim=(1, dim), dropout=dropout)
        self.edge_ablation = edge_ablation

    def forward(self, g: GSGraphInput) -> torch.Tensor:
        ea = g.edge_attr.unsqueeze(1)                       # [E, 1, D]: pinned turn-mean is the identity
        if self.edge_ablation:
            ea = torch.zeros_like(ea)
        return self.gat(g.x_node, g.edge_index, ea).squeeze(-1)


def gs_loss(logits: torch.Tensor, y: torch.Tensor, node_mask: torch.Tensor) -> torch.Tensor:
    if y is None:
        raise ValueError("G's supervised objective needs y_fit_only from the typed trainer boundary")
    m = node_mask
    if int(m.sum()) == 0:
        raise ValueError("no observable node")
    return F.binary_cross_entropy_with_logits(logits[m], y[m].float())


# ============================================================================ BlindGuard
class BlindGuardPatchedPort(nn.Module):
    """Pinned project-patched GATSCL, type 0, used through encode / neg_all only."""

    def __init__(self, dim: int = 384, hidden: int = 1024, out: int = 512):
        super().__init__()
        GATSCL = load_pinned_blindguard_GATSCL()
        self.m = GATSCL(in_channels=dim, hidden_channels=hidden, out_channels=out, type=0)

    @staticmethod
    def edge_index_from_adjacency(adj: torch.Tensor) -> torch.Tensor:
        src, dst = adj.nonzero(as_tuple=True)
        return torch.stack([src, dst])                      # source -> destination; encode() transposes to incoming

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        return self.m.encode(x, edge_index)

    def loss(self, z: torch.Tensor, anomaly_idx: torch.Tensor, tau: float = 0.3) -> torch.Tensor:
        return self.m.neg_all(z, anomaly_idx, tem=tau)


def blind_native_corruption(x: torch.Tensor, gen: torch.Generator, k: int = 3, strength: float = 0.8
                            ) -> Tuple[torch.Tensor, torch.Tensor]:
    """Patched native rule: min(k, N) random actors, x + strength * ||x|| * eps/||eps||."""
    n = x.shape[0]
    idx = torch.zeros(n, dtype=torch.long)
    idx[torch.randperm(n, generator=gen)[:min(k, n)]] = 1
    noise = F.normalize(torch.randn(x.shape, generator=gen), dim=1).to(x.device)
    idx = idx.to(x.device)
    return x + noise * strength * x.norm(dim=1, keepdim=True) * idx.unsqueeze(1), idx


# ============================================================================ MH-Guard V2
def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    m = mask.to(values.dtype).unsqueeze(-1)
    cnt = m.sum(dim=1)
    avail = cnt.squeeze(-1) > 0
    return (values * m).sum(dim=1) / cnt.clamp(min=1.0), avail


class RelationFiLM(nn.Module):
    """R1: [gamma; beta] = MLP_2([E_send(r_i); E_recv(r_j)]), identity at init (gamma=1, beta=0)."""

    def __init__(self, h: int, n_roles: int, rank: int = 8):
        super().__init__()
        self.send = nn.Embedding(n_roles, rank)
        self.recv = nn.Embedding(n_roles, rank)
        self.mlp = nn.Sequential(nn.Linear(2 * rank, rank), nn.GELU(), nn.Linear(rank, 2 * h))
        final = self.mlp[-1]
        with torch.no_grad():
            final.weight.zero_()
            final.bias[:h].fill_(1.0)
            final.bias[h:].fill_(0.0)
        self.h = h

    def forward(self, sender_role: torch.Tensor, receiver_role: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gb = self.mlp(torch.cat([self.send(sender_role), self.recv(receiver_role)], dim=-1))
        return gb[:, :self.h], gb[:, self.h:]


class MHGuardModelV2(nn.Module):
    def __init__(self, dim: int = 384, h: int = 256, z_dim: int = 128, n_roles: int = 5, relation_mode: str = "R0",
                 role_rank: int = 8, dropout: float = 0.1):
        super().__init__()
        if relation_mode not in ("R0", "R1"):
            raise ValueError("relation arms are exactly R0 and R1")
        self.relation_mode = relation_mode
        self.phi = nn.Linear(dim, h)
        self.msg = nn.Linear(h, h)
        self.film = RelationFiLM(h, n_roles, role_rank) if relation_mode == "R1" else None
        self.g_theta = nn.Sequential(nn.Linear(4 * h, h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, z_dim))
        self.h = h

    def pool(self, values: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return _masked_mean(F.gelu(self.phi(values)), mask)

    def forward(self, m: MHGuardCheckpointInputV2, return_intermediates: bool = False):
        N = len(m.actor_ids)
        hc, ac = self.pool(m.actor_current_source_values, m.actor_current_source_mask)
        hh, ah = self.pool(m.actor_history_source_values, m.actor_history_source_mask)
        h_self = torch.where(ac.unsqueeze(-1), 0.5 * hh + 0.5 * hc, hh)
        scorable = ah & m.actor_scorable_mask.to(ah.device)
        v_e, a_e = self.pool(m.arc_source_values, m.arc_source_mask)
        m_e = self.msg(v_e)
        if self.relation_mode == "R1":
            gamma, beta = self.film(m.sender_role_index, m.receiver_role_index)      # R1 reads the role tensors
            h_e = F.gelu(gamma * m_e + beta)
        else:
            h_e = F.gelu(m_e)                                                         # R0 never touches role tensors
        src, dst = m.arc_index_src_dst[0], m.arc_index_src_dst[1]
        out_sum = torch.zeros((N, self.h), device=h_e.device, dtype=h_e.dtype).index_add(0, src, h_e)
        in_sum = torch.zeros((N, self.h), device=h_e.device, dtype=h_e.dtype).index_add(0, dst, h_e)
        ones = torch.ones(h_e.shape[0], device=h_e.device, dtype=h_e.dtype)
        out_cnt = torch.zeros(N, device=h_e.device, dtype=h_e.dtype).index_add(0, src, ones)
        in_cnt = torch.zeros(N, device=h_e.device, dtype=h_e.dtype).index_add(0, dst, ones)
        out_v = out_sum / out_cnt.clamp(min=1.0).unsqueeze(-1)
        in_v = in_sum / in_cnt.clamp(min=1.0).unsqueeze(-1)
        if int(scorable.sum()) > 0:
            g = h_self[scorable].mean(dim=0, keepdim=True).expand(N, -1)
        else:
            g = torch.zeros_like(h_self)
        feats = torch.cat([h_self, out_v, in_v, g], dim=-1)
        z = F.normalize(self.g_theta(feats), dim=-1)
        views = {"self": ah, "out": out_cnt > 0, "in": in_cnt > 0, "global": scorable.any().expand(N)}
        if return_intermediates:
            views = dict(views, h_self=h_self, v_e=v_e, h_e=h_e, out_v=out_v, in_v=in_v, global_v=g, feats=feats)
        return z, scorable, views


def mh_gauss_corruption_on_view(view: AgentRoundGraphViewV2, target_actors: Sequence[int], alpha: float,
                                gen: torch.Generator) -> AgentRoundGraphViewV2:
    """GAUSS recipe on every source authored by the target actors; renormalised to the original norm.
    Same source rows feed current/history/arc bags, so all memberships change consistently."""
    X = view.source_embedding_unit
    sel = torch.zeros(X.shape[0], dtype=torch.bool)
    for a in target_actors:
        sel |= view.source_author_index == int(a)
    eps = torch.randn(X.shape, generator=gen)
    eps = eps / eps.norm(dim=1, keepdim=True).clamp(min=1e-8)
    norm = X.norm(dim=1, keepdim=True)
    xc = X + alpha * norm * eps
    xc = xc / xc.norm(dim=1, keepdim=True).clamp(min=1e-8) * norm
    Xn = torch.where(sel.unsqueeze(-1), xc, X)
    return replace(view, source_embedding_unit=Xn)


def mh_supcon_l0(z_clean: torch.Tensor, roles_clean: torch.Tensor, z_corrupt: torch.Tensor, roles_corrupt: torch.Tensor,
                 temperature: float = 0.1) -> Tuple[torch.Tensor, Dict[str, int]]:
    z = torch.cat([z_clean, z_corrupt])
    pseudo = torch.cat([torch.zeros(z_clean.shape[0], dtype=torch.long), torch.ones(z_corrupt.shape[0], dtype=torch.long)]).to(z.device)
    roles = torch.cat([roles_clean, roles_corrupt]).to(z.device)
    return supcon_with_accounting(z, pseudo, roles, temperature=temperature)
