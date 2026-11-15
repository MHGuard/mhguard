"""One encode dispatcher for every trainable family (review B5): MH-Guard cells and the two MLP baselines take the
MH checkpoint input; native BlindGuard and the role-aware Blind extension take the per-checkpoint BlindGuard input
(user 2026-09-13: every comparator is scored at every checkpoint). Returns (z [N,d], scorable [N], roles [N])."""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
import torch

from mhguard.view_v2 import adapters as AD
from mhguard.view_v2.models_v2 import BlindGuardPatchedPort
from mhguard.view_v2.training_smoke import _to_device
from mhguard.view_v2.view_builder import AgentRoundGraphViewV2

MH_STYLE = (None, "EGO_ONLY_MLP", "TYPED_ARC_MLP")
BLIND_STYLE = ("NATIVE_BLINDGUARD", "ROLE_AWARE_BLIND_EXTENSION")
SUPERVISED = ("NATIVE_G_SAFEGUARD",)


def family_style(baseline_family) -> str:
    if baseline_family in MH_STYLE:
        return "MH"
    if baseline_family in BLIND_STYLE:
        return "BLIND"
    if baseline_family in SUPERVISED:
        return "SUPERVISED"
    raise ValueError(f"unregistered family {baseline_family!r}")


@torch.no_grad()
def encode_view(model: torch.nn.Module, view: AgentRoundGraphViewV2, *, family, relation: str, device: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    style = family_style(family)
    roles = [view.role_vocabulary[int(i)] for i in view.actor_public_role_index.tolist()]
    if style == "MH":
        m = _to_device(AD.adapt_mh_v2(view, relation), device)
        o = model(m)
        return o.z.detach().cpu().numpy(), o.scorable.detach().cpu().numpy().astype(bool), roles
    if style == "BLIND":
        b = AD.adapt_bg_per_checkpoint_v2(view)
        x, adj = b.x_actor.to(device), b.adjacency_src_dst.to(device)
        if family == "NATIVE_BLINDGUARD":
            z = model(x, BlindGuardPatchedPort.edge_index_from_adjacency(b.adjacency_src_dst).to(device))
        else:
            z = model.encode(x, adj, view.actor_public_role_index.to(device))
        return z.detach().cpu().numpy(), b.actor_mask.numpy().astype(bool), roles
    raise PermissionError(f"{family}: the supervised G path has its own scorer (score_gs); it never enters the normal-model encoder dispatcher")
