"""Neural baseline families beyond the pinned native ports (P8 §7 / P8 YAML baseline_methods):
EGO_ONLY_MLP (own pooled sources only), TYPED_ARC_MLP (self + outgoing arcs typed by receiver role +
incoming arcs typed by sender role, fixed slots, no graph propagation), ROLE_AWARE_BLIND_EXTENSION
(BlindGuard self / incoming-neighbour / global views + a learned public-role embedding, native SCL loss).
NATIVE_BLINDGUARD and NATIVE_G_SAFEGUARD remain the pinned ports in ``view_v2.models_v2``.
Each family: 4 numeric configurations x 3 seeds + selected configuration full refit x 5 seeds (17), cap 90
in total; results are hidden from the MH selector until the MH decision is terminal.
Exact bindings are DRAFT until the user ratifies them (P8 blocker: comparator exact bindings).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from mhguard.view_v2.adapters import MHGuardCheckpointInputV2

from .cells import CellConfig
from .model import MHGuardP8J1, ModelOutput, Pool

NEURAL_BASELINE_FAMILIES = ("NATIVE_BLINDGUARD", "NATIVE_G_SAFEGUARD", "EGO_ONLY_MLP", "TYPED_ARC_MLP", "ROLE_AWARE_BLIND_EXTENSION")
BINDING_STATUS = "DRAFT_BINDING_REQUIRES_USER_RATIFICATION"


def ego_only_config(h: int = 256, z: int = 128, dropout: float = 0.1) -> CellConfig:
    """EGO_ONLY_MLP = phi -> MEAN over own sources -> g_theta, no arc / neighbour / global view."""
    return CellConfig("R0", "MEAN", "GAUSS", "L0", "CONCAT", h=h, z=z, dropout=dropout, readouts=("self",), ablation_of="BASELINE:EGO_ONLY_MLP")


class EgoOnlyMLP(MHGuardP8J1):
    def __init__(self, dim: int = 384, h: int = 256, z: int = 128, dropout: float = 0.1):
        super().__init__(ego_only_config(h, z, dropout), dim=dim)


class TypedArcMLP(nn.Module):
    """Non-graph: [h_self ; out arcs pooled per RECEIVER role (R slots) ; in arcs pooled per SENDER role (R slots)] -> MLP -> z."""

    def __init__(self, dim: int = 384, h: int = 128, z: int = 128, n_roles: int = 5, dropout: float = 0.1):
        super().__init__()
        self.phi = nn.Linear(dim, h)
        self.pool = Pool(h, "MEAN")
        self.n_roles, self.h = n_roles, h
        self.mlp = nn.Sequential(nn.Linear(h * (1 + 2 * n_roles), h), nn.GELU(), nn.Dropout(dropout), nn.Linear(h, z))

    def forward(self, m: MHGuardCheckpointInputV2, **_) -> ModelOutput:
        N = len(m.actor_ids)
        dev = m.actor_history_source_values.device
        hh, ah = self.pool(F.gelu(self.phi(m.actor_history_source_values)), m.actor_history_source_mask)
        v_e, a_e = self.pool(F.gelu(self.phi(m.arc_source_values)), m.arc_source_mask)
        src, dst = m.arc_index_src_dst[0], m.arc_index_src_dst[1]
        out_slots = torch.zeros((N, self.n_roles, self.h), device=dev)
        in_slots = torch.zeros((N, self.n_roles, self.h), device=dev)
        out_cnt = torch.zeros((N, self.n_roles), device=dev)
        in_cnt = torch.zeros((N, self.n_roles), device=dev)
        for e in range(v_e.shape[0]):
            if not bool(a_e[e]):
                continue
            out_slots[src[e], m.receiver_role_index[e]] += v_e[e]; out_cnt[src[e], m.receiver_role_index[e]] += 1
            in_slots[dst[e], m.sender_role_index[e]] += v_e[e]; in_cnt[dst[e], m.sender_role_index[e]] += 1
        out_slots = out_slots / out_cnt.clamp(min=1).unsqueeze(-1)
        in_slots = in_slots / in_cnt.clamp(min=1).unsqueeze(-1)
        feats = torch.cat([hh, out_slots.reshape(N, -1), in_slots.reshape(N, -1)], dim=-1)
        z = F.normalize(self.mlp(feats), dim=-1)
        scorable = ah & m.actor_scorable_mask.to(dev)
        u = F.normalize((m.actor_history_source_values * m.actor_history_source_mask.unsqueeze(-1).float()).sum(1), dim=-1)
        avail = torch.stack([ah, (out_cnt.sum(1) > 0), (in_cnt.sum(1) > 0), torch.zeros(N, dtype=torch.bool, device=dev)], 1)
        return ModelOutput(z, None, scorable, avail, None, u, {"typed_arc_slots_use_role_pairs_as_fixed_slots": torch.tensor(True)})


class RoleAwareBlindExtension(nn.Module):
    """Blind views (self, D^-1/2 A_in D^-1/2 self, global mean) + learned public-role embedding -> fc -> z; fc1 projection head."""

    def __init__(self, dim: int = 384, out: int = 512, n_roles: int = 5, role_dim: int = 16):
        super().__init__()
        self.role = nn.Embedding(n_roles, role_dim)
        self.fc = nn.Linear(3 * dim + role_dim, out)
        self.fc1 = nn.Linear(out, out)

    @staticmethod
    def incoming_normalised(adj_src_dst: torch.Tensor) -> torch.Tensor:
        a = adj_src_dst.t()                                            # incoming orientation, no self loop
        deg = a.sum(dim=1)
        d = deg.pow(-0.5)
        d[torch.isinf(d)] = 0.0
        return d.view(-1, 1) * a * d.view(1, -1)

    def encode(self, x: torch.Tensor, adj_src_dst: torch.Tensor, role_index: torch.Tensor) -> torch.Tensor:
        x_nei = self.incoming_normalised(adj_src_dst) @ x
        x_g = x.mean(0, keepdim=True).expand_as(x)
        return self.fc(torch.cat([x, x_nei, x_g, self.role(role_index)], dim=1))

    def loss(self, z: torch.Tensor, anomaly_idx: torch.Tensor, tau: float = 0.3) -> torch.Tensor:
        emb = F.normalize(self.fc1(F.relu(z)), p=2, dim=-1)
        sim = torch.exp(emb @ emb.t() / tau)
        mask = (anomaly_idx.unsqueeze(1) == anomaly_idx.unsqueeze(0)).int()
        pos = mask - torch.eye(mask.size(0), dtype=mask.dtype, device=mask.device)
        neg = (sim * (1 - mask)).sum(1, keepdim=True)
        n_pos = pos.sum(1)
        val = -((torch.log(sim / (1e-8 + sim + neg)) * pos).sum(1)) / n_pos.clamp(min=1)
        return val[n_pos > 0].mean()


@dataclass(frozen=True)
class BaselineFamilyPlan:
    family: str
    numeric_configurations: int = 4
    seeds_per_configuration: int = 3
    selected_seed_expansion: int = 2          # user 2026-09-14: the selected configuration gets r3/r4 (5 replicates like an MH finalist); the fixed-epoch full refit is superseded
    binding_status: str = BINDING_STATUS

    @property
    def fits(self) -> int:
        return self.numeric_configurations * self.seeds_per_configuration + self.selected_seed_expansion


def baseline_plan() -> Dict[str, BaselineFamilyPlan]:
    plans = {f: BaselineFamilyPlan(f) for f in NEURAL_BASELINE_FAMILIES}
    assert sum(p.fits for p in plans.values()) == 70        # 5 families x (12 search + 2 expansion); the ratified ceiling stays 90 (85 + 5 reserve)
    return plans
