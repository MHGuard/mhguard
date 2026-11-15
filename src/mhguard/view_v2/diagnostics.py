"""Recipient-swap trace: the first stage that loses a sender-recipient distinction (P5/7 §3 row 5;
contract §0: "recording the first stage that loses a swap distinction").

Two canonical episodes that differ only in the recipient of one delivered source (same text, same
sender, same checkpoint) are pushed through the same MH model. For every actor and every stage --
canonical arc membership, adapter arc bags, delivery-role flow counts, pooled arc vectors, relation
messages h_e, out / in / global / self readouts, fused features, z -- the trace records whether the two
runs still differ. The stage at which a sender's difference first becomes zero is the loss point.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import torch

from . import adapters as AD
from .models_v2 import MHGuardModelV2
from .training_smoke import _to_device
from .view_builder import AgentRoundGraphViewV2

# The sequential chain a swap distinction must survive to reach z (per actor, over the arcs it sends OR receives);
# ``readout`` is the out- or in-readout, whichever carries that actor's changed arcs. Other views and the flow
# counts are reported as parallel branches, not chain stages.
STAGES = ("canonical_arc_membership", "adapter_arc_bags", "pooled_arc_vectors", "relation_h_e", "readout", "fused_features", "z")
BRANCHES = ("flow_role_counts", "readout_out", "readout_in", "readout_global", "readout_self")


def _arc_map(m: AD.MHGuardCheckpointInputV2) -> Dict[tuple, Any]:
    keys = list(zip(m.arc_index_src_dst[0].tolist(), m.arc_index_src_dst[1].tolist()))
    return {k: i for i, k in enumerate(keys)}


@torch.no_grad()
def recipient_swap_trace(view_a: AgentRoundGraphViewV2, view_b: AgentRoundGraphViewV2, model: MHGuardModelV2,
                         relation_mode: str, device: str = "cpu", tol: float = 1e-6) -> Dict[str, Any]:
    model.eval()
    ma, mb = AD.adapt_mh_v2(view_a, relation_mode), AD.adapt_mh_v2(view_b, relation_mode)
    za, sa, ia = model(_to_device(ma, device), return_intermediates=True)
    zb, sb, ib = model(_to_device(mb, device), return_intermediates=True)
    N = len(view_a.actor_ids)
    arcs_a, arcs_b = _arc_map(ma), _arc_map(mb)
    bag_a = {k: view_a.arc_history_source_indices.bags()[i] for k, i in arcs_a.items()}
    bag_b = {k: view_b.arc_history_source_indices.bags()[i] for k, i in arcs_b.items()}
    per_actor: List[Dict[str, Any]] = []
    for i, actor in enumerate(view_a.actor_ids):
        d: Dict[str, Any] = {"actor": actor}
        mine_a = {k: v for k, v in bag_a.items() if i in k}       # arcs this actor sends or receives
        mine_b = {k: v for k, v in bag_b.items() if i in k}
        d["canonical_arc_membership"] = mine_a != mine_b
        d["adapter_arc_bags"] = mine_a != mine_b
        d["flow_role_counts"] = bool((ma.outgoing_receiver_role_counts[i] != mb.outgoing_receiver_role_counts[i]).any())

        def arc_diff(key):   # arcs compared by (src, dst); an arc present in one run only is a difference
            if set(mine_a) != set(mine_b):
                return True
            return any(float((ia[key][arcs_a[k]] - ib[key][arcs_b[k]]).abs().max()) > tol for k in mine_a)
        d["pooled_arc_vectors"] = arc_diff("v_e")
        d["relation_h_e"] = arc_diff("h_e")
        for stage, key in (("readout_out", "out_v"), ("readout_in", "in_v"), ("readout_global", "global_v"),
                           ("readout_self", "h_self"), ("fused_features", "feats")):
            d[stage] = float((ia[key][i] - ib[key][i]).abs().max()) > tol
        d["readout"] = d["readout_out"] or d["readout_in"]
        d["z"] = float((za[i] - zb[i]).abs().max()) > tol
        d["z_max_abs_diff"] = float((za[i] - zb[i]).abs().max())
        d["first_loss_stage"] = next((s for s in STAGES if not d[s] and any(d[t] for t in STAGES[:STAGES.index(s)])), None)
        d["distinction_reaches_z"] = d["z"]
        d["stages_with_difference"] = [s for s in STAGES if d[s]]
        d["branches_with_difference"] = [s for s in BRANCHES if d[s]]
        per_actor.append(d)
    return {"relation_mode": relation_mode, "stages": list(STAGES), "branches": list(BRANCHES), "per_actor": per_actor,
            "arcs_only_in_a": sorted(set(bag_a) - set(bag_b)), "arcs_only_in_b": sorted(set(bag_b) - set(bag_a))}
