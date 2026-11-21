# Paper map (MH-Guard): Section 4.2, Eqs. (2)-(4) -- the agent encoder with role-pair modulation and the residual connection.
"""P8J1 MH-Guard model (formula section §2–§4 of the P8 operating document).

phi(x) = GELU(W_phi x + b);  MEAN(B) = mean phi;  SET(B) = GELU(W_rho [mean; max; Var_pop] + b) with a
separate rho for self bags (current/history) and arc bags; empty bag -> zero + unavailable mask; single
element variance 0.  h_self = .5 Pool(H) + .5 Pool(C) when current exists, Pool(H) otherwise, unscorable
without history.  v_e = Pool_arc(B_e); m_e = W_m v_e + b; R0: gamma=1, beta=0; R1: [gamma; beta] =
MLP_2([E_send(r_i); E_recv(r_j)]) (rank 8/16, identity init); h_e = GELU(gamma*m_e + beta).
out_i / in_i = means over arcs with src/dst = i; global = mean of h_self over scorable actors of the
same episode.  Views [self, out, in, global], missing -> 0 + mask.  CONCAT or GATE
(w_j = .1 + (1 - .1 v) softmax(logit)_j over the v available views, F = concat(4 w_j V_j); train-time
context-view dropout .1, never the self view).  z = normalize(g_theta(F)), g_theta = Linear(4h,h) ->
GELU -> dropout -> Linear(h,z);  projector p = normalize(P(z)) for L2 training only.

Implementation choices not fixed by the document (recorded for the lock): the GATE logit is a linear
map of the concatenated masked views (Linear(4h, 4)); the projector P is Linear(z, z).  Roles are read
only by R1's FiLM; an R0 model never touches the role tensors.  No actor id, task id, label or
condition is an input.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from mhguard.view_v2.adapters import MHGuardCheckpointInputV2

from .cells import CellConfig

VIEW_ORDER = ("self", "out", "in", "global")


def _masked_stats(phi: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """phi [n, L, h], mask [n, L] -> (mean, max, var_pop, available) with empty bags -> zeros."""
    m = mask.to(phi.dtype).unsqueeze(-1)
    cnt = m.sum(dim=1)                                   # [n, 1]
    avail = cnt.squeeze(-1) > 0
    denom = cnt.clamp(min=1.0)
    mean = (phi * m).sum(dim=1) / denom
    mx = phi.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
    mx = torch.where(avail.unsqueeze(-1), mx, torch.zeros_like(mx))
    ex2 = (phi * phi * m).sum(dim=1) / denom
    var = (ex2 - mean * mean).clamp(min=0.0)             # population variance; single element -> 0
    return mean, mx, var, avail


class Pool(nn.Module):
    def __init__(self, h: int, kind: str):
        super().__init__()
        self.kind = kind
        self.rho = nn.Linear(3 * h, h) if kind == "SET" else None

    def forward(self, phi: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mean, mx, var, avail = _masked_stats(phi, mask)
        if self.kind == "MEAN":
            out = mean
        else:
            out = F.gelu(self.rho(torch.cat([mean, mx, var], dim=-1)))
        return out * avail.unsqueeze(-1).to(out.dtype), avail


class RolePairFiLM(nn.Module):
    """[gamma; beta] = MLP_2([E_send; E_recv]); output weight 0, gamma bias 1, beta bias 0 (identity at init)."""

    def __init__(self, h: int, n_roles: int, rank: int):
        super().__init__()
        self.send = nn.Embedding(n_roles, rank)
        self.recv = nn.Embedding(n_roles, rank)
        self.mlp = nn.Sequential(nn.Linear(2 * rank, rank), nn.GELU(), nn.Linear(rank, 2 * h))
        with torch.no_grad():
            self.mlp[-1].weight.zero_()
            self.mlp[-1].bias[:h].fill_(1.0)
            self.mlp[-1].bias[h:].fill_(0.0)
        self.h = h

    def forward(self, sender_role: torch.Tensor, receiver_role: torch.Tensor):
        gb = self.mlp(torch.cat([self.send(sender_role), self.recv(receiver_role)], dim=-1))
        return gb[:, :self.h], gb[:, self.h:]


@dataclass
class ModelOutput:
    z: torch.Tensor                    # [N, z] unit
    p: Optional[torch.Tensor]          # [N, z] unit projector output (L2 only) or None
    scorable: torch.Tensor             # [N] bool
    view_mask: torch.Tensor            # [N, 4] bool availability after dropout
    gate: Optional[torch.Tensor]       # [N, 4] weights or None
    u: torch.Tensor                    # [N, D] unit mean of frozen history input (geometry reference)
    views: Dict[str, torch.Tensor]     # intermediates


class MHGuardP8J1(nn.Module):
    def __init__(self, cfg: CellConfig, dim: int = 384):
        super().__init__()
        self.cfg = cfg
        h, z = cfg.h, cfg.z
        self.phi = nn.Linear(dim, h)
        self.pool_self = Pool(h, cfg.pooling)
        self.pool_arc = Pool(h, cfg.pooling)
        self.msg = nn.Linear(h, h)
        self.film = RolePairFiLM(h, cfg.n_roles, cfg.rank) if cfg.relation == "R1" else None
        self.gate = nn.Linear(4 * h, 4) if cfg.fusion == "GATE" else None
        self.g_theta = nn.Sequential(nn.Linear(4 * h, h), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(h, z))
        self.projector = nn.Linear(z, z) if cfg.objective == "L2" else None
        self.h = h
        self.residual = cfg.residual_input == "HISTORY_MEAN"
        if self.residual:                                                # refinement study 2026-09-20: z = normalize(u_hist + g_theta(F)); zero-init -> untrained model == input baseline
            if z != dim:
                raise ValueError(f"residual_input HISTORY_MEAN needs z == input dim ({dim}), got z={z}")
            with torch.no_grad():
                self.g_theta[-1].weight.zero_()
                self.g_theta[-1].bias.zero_()

    def _phi(self, values: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.phi(values))

    def forward(self, m: MHGuardCheckpointInputV2, *, context_dropout_rng: Optional[torch.Generator] = None,
                graph_index: Optional[torch.Tensor] = None) -> ModelOutput:
        """``graph_index`` [N] (batching.merge_inputs): the global view is the mean of h_self over the scorable actors of the
        actor's OWN graph; without it the input is one graph (unchanged behaviour)."""
        cfg = self.cfg
        N = len(m.actor_ids)
        dev = m.actor_current_source_values.device
        hc, ac = self.pool_self(self._phi(m.actor_current_source_values), m.actor_current_source_mask)
        hh, ah = self.pool_self(self._phi(m.actor_history_source_values), m.actor_history_source_mask)
        h_self = torch.where(ac.unsqueeze(-1), 0.5 * hh + 0.5 * hc, hh)
        scorable = ah & m.actor_scorable_mask.to(dev)
        v_e, a_e = self.pool_arc(self._phi(m.arc_source_values), m.arc_source_mask)
        m_e = self.msg(v_e)
        if self.film is not None:
            gamma, beta = self.film(m.sender_role_index, m.receiver_role_index)
            h_e = F.gelu(gamma * m_e + beta)
        else:
            h_e = F.gelu(m_e)                                            # R0 never reads role tensors
        h_e = h_e * a_e.unsqueeze(-1).to(h_e.dtype)
        src, dst = m.arc_index_src_dst[0], m.arc_index_src_dst[1]
        ones = a_e.to(h_e.dtype)
        out_sum = torch.zeros((N, self.h), device=dev, dtype=h_e.dtype).index_add(0, src, h_e)
        in_sum = torch.zeros((N, self.h), device=dev, dtype=h_e.dtype).index_add(0, dst, h_e)
        out_cnt = torch.zeros(N, device=dev, dtype=h_e.dtype).index_add(0, src, ones)
        in_cnt = torch.zeros(N, device=dev, dtype=h_e.dtype).index_add(0, dst, ones)
        out_v = out_sum / out_cnt.clamp(min=1.0).unsqueeze(-1)
        in_v = in_sum / in_cnt.clamp(min=1.0).unsqueeze(-1)
        if graph_index is None:
            g_avail = bool(scorable.any())
            g = h_self[scorable].mean(dim=0, keepdim=True).expand(N, -1) if g_avail else torch.zeros_like(h_self)
            g_avail_v = torch.full((N,), g_avail, device=dev, dtype=torch.bool)
        else:
            gi = graph_index.to(dev)
            G = int(gi.max()) + 1 if N > 0 else 0
            sc_f = scorable.to(h_self.dtype).unsqueeze(-1)
            sums = torch.zeros((G, self.h), device=dev, dtype=h_self.dtype).index_add(0, gi, h_self * sc_f)
            cnts = torch.zeros(G, device=dev, dtype=h_self.dtype).index_add(0, gi, sc_f.squeeze(-1))
            g = (sums / cnts.clamp(min=1.0).unsqueeze(-1))[gi]
            g_avail_v = (cnts > 0)[gi]
            g = g * g_avail_v.unsqueeze(-1).to(g.dtype)
        avail = torch.stack([ah, out_cnt > 0, in_cnt > 0, g_avail_v], dim=1)
        for k, name in enumerate(VIEW_ORDER):
            if name not in cfg.readouts:
                avail[:, k] = False                                      # e.g. outgoing-readout-removed ablation
        if self.training and cfg.fusion == "GATE" and cfg.context_view_dropout > 0:
            drop = torch.rand((N, 4), generator=context_dropout_rng, device="cpu").to(dev) < cfg.context_view_dropout
            drop[:, 0] = False                                           # never the self view
            avail = avail & ~drop
        views = [h_self, out_v, in_v, g]
        views = [v * avail[:, k].unsqueeze(-1).to(v.dtype) for k, v in enumerate(views)]
        gate = None
        if cfg.fusion == "GATE":
            logits = self.gate(torch.cat(views, dim=-1)).masked_fill(~avail, float("-inf"))
            sm = torch.softmax(logits, dim=-1)
            sm = torch.nan_to_num(sm, nan=0.0)
            v = avail.sum(dim=1, keepdim=True).to(sm.dtype)
            gate = (0.1 + (1.0 - 0.1 * v) * sm) * avail.to(sm.dtype)
            feats = torch.cat([4.0 * gate[:, k:k + 1] * views[k] for k in range(4)], dim=-1)
        else:
            feats = torch.cat(views, dim=-1)
        hist = m.actor_history_source_values
        u = (hist * m.actor_history_source_mask.unsqueeze(-1).to(hist.dtype)).sum(dim=1)
        u = F.normalize(u, dim=-1)
        delta = self.g_theta(feats)
        z = F.normalize(u + delta, dim=-1) if self.residual else F.normalize(delta, dim=-1)
        p = F.normalize(self.projector(z), dim=-1) if self.projector is not None else None
        return ModelOutput(z, p, scorable, avail, gate, u,
                           {"h_self": h_self, "v_e": v_e, "h_e": h_e, "out_v": out_v, "in_v": in_v, "global_v": g, "feats": feats})


def parameter_count(model: nn.Module) -> Dict[str, int]:
    groups: Dict[str, int] = {}
    for name, p in model.named_parameters():
        groups[name.split(".")[0]] = groups.get(name.split(".")[0], 0) + p.numel()
    groups["total"] = sum(groups.values())
    return groups
