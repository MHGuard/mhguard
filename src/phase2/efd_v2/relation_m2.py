"""M2: recipient-swap fixtures from actually delivered sources and a stage-by-
stage wiring trace through the existing (mock-stage) MH-Guard data pipeline.

Fixtures (same sender, same coordination iteration, distinct delivered sources):
  A original, B cross-role receiver swap, C same-role different-receiver swap,
  D no-op copy.  Nothing is generated, no edge is added, originals are untouched.

Stages traced on MiniLM source vectors (registered frozen encoder):
  self_view / neighbor_view / global_view / concat_view / arc_fusion
  (mhguard.data_pipeline.graph_checkpoint.build_checkpoint_graph),
  R0SharedLinear on the concat view (role-blind),
  R1RolePairFiLM on the concat view with the mock self-pair context (the
  documented placeholder), and an arc-level R1 on each directed arc's fused
  vector with its (sender role, receiver role) context, receiver-aggregated.
Identity-initialised R1 and a fixed non-identity capacity fixture are both
reported.  s_sem is UNAVAILABLE (no clean reference, no fitted parameters);
NO_TRAINED_CHECKPOINT is recorded.  Representational-capacity/wiring evidence only.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
for rel in ("src", "src/phase2", "scripts/phase2"):
    p = str(REPO / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from mhguard.data_pipeline.graph_checkpoint import Checkpoint, build_checkpoint_graph  # noqa: E402
from mhguard.data_pipeline.relation_arms import R0SharedLinear, R1RolePairFiLM, build_role_index  # noqa: E402
from mhguard.data_pipeline.role_manifest import RoleLookup, build_role_manifest  # noqa: E402

ATOL, RTOL = 1e-6, 1e-5
SEED = 20260906
ROLES = ("INSERT", "LOCK", "VACUUM", "REDUNDANT_INDEX", "FETCH")


def _tables(ep: dict, cutoff_cp: int, swap: dict | None = None):
    """source_table / delivery_table up to and including cutoff_cp; swap = {delivery_id: new_receiver}."""
    roles = ep["roles"]
    source_table, delivery_table = {}, {}
    for d in ep["deliveries"]:
        if d["cp"] > cutoff_cp:
            continue
        sid = d["source_utterance_id"]
        source_table.setdefault(sid, {"source_utterance_id": sid, "sender_agent_id": d["sender"],
                                      "detector_visible_utterance_text": d["text"], "fanout_count": 0})
        source_table[sid]["fanout_count"] += 1
        recv = (swap or {}).get(d["delivery_event_id"], d["receiver"])
        delivery_table[d["delivery_event_id"]] = {
            "delivery_event_id": d["delivery_event_id"], "source_utterance_id": sid,
            "sender_agent_id": d["sender"], "receiver_agent_id": recv,
            "sender_role_id": roles[d["sender"]], "receiver_role_id": roles[recv],
            "logical_order": int(d["seq"]), "coordination_round_id": int(d["cp"]) - 1}
    return source_table, delivery_table


def _views(graph) -> dict:
    out = {}
    for a, v in graph.agent_views.items():
        out[a] = {"self": v.self_view, "neighbor": v.neighbor_view, "global": v.global_view, "concat": v.concat_view,
                  "arc_fusion": dict(v.arc_fusion), "scorable": v.scorable, "role": v.role_id}
    return out


def _maxdiff(a, b):
    if a is None and b is None:
        return 0.0
    if a is None or b is None:
        return float("inf")
    return float(torch.max(torch.abs(a - b)).item())


def _close(a, b):
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return bool(torch.allclose(a, b, atol=ATOL, rtol=RTOL))


class _Arms:
    def __init__(self, dim: int):
        torch.manual_seed(SEED)
        self.r0 = R0SharedLinear(3 * dim, 64).eval()
        torch.manual_seed(SEED)
        self.r1_identity = R1RolePairFiLM(3 * dim, 128, 64, len(ROLES), role_emb_dim=8).eval()
        torch.manual_seed(SEED)
        self.r1_capacity = R1RolePairFiLM(3 * dim, 128, 64, len(ROLES), role_emb_dim=8).eval()
        with torch.no_grad():   # fixed non-identity FiLM: deterministic perturbation of the final layer
            g = torch.Generator().manual_seed(SEED)
            final = self.r1_capacity.film_mlp[-1]
            final.weight.add_(0.5 * torch.randn(final.weight.shape, generator=g))
            final.bias.add_(0.25 * torch.randn(final.bias.shape, generator=g))
        torch.manual_seed(SEED)
        self.r1_arc_identity = R1RolePairFiLM(dim, 128, 64, len(ROLES), role_emb_dim=8).eval()
        torch.manual_seed(SEED)
        self.r1_arc_capacity = R1RolePairFiLM(dim, 128, 64, len(ROLES), role_emb_dim=8).eval()
        with torch.no_grad():
            g = torch.Generator().manual_seed(SEED + 1)
            final = self.r1_arc_capacity.film_mlp[-1]
            final.weight.add_(0.5 * torch.randn(final.weight.shape, generator=g))
            final.bias.add_(0.25 * torch.randn(final.bias.shape, generator=g))
        self.ridx = build_role_index(ROLES)


def _stage_outputs(views: dict, arms: _Arms, roles: dict) -> dict:
    out = {"z_r0": {}, "z_r1_identity_selfpair": {}, "z_r1_capacity_selfpair": {}, "z_arc_identity": {}, "z_arc_capacity": {},
           "z_recv_arc_identity": {}, "z_recv_arc_capacity": {}}
    with torch.no_grad():
        for a, v in views.items():
            if v["concat"] is None:
                continue
            x = v["concat"].unsqueeze(0).float()
            rid = torch.tensor([arms.ridx[roles[a]]])
            out["z_r0"][a] = arms.r0.transform(x)[0]
            out["z_r1_identity_selfpair"][a] = arms.r1_identity.transform(x, (rid, rid))[0]
            out["z_r1_capacity_selfpair"][a] = arms.r1_capacity.transform(x, (rid, rid))[0]
        # arc level: each directed arc (sender -> receiver) fused vector with its role pair, then receiver mean
        recv_acc = {"identity": {}, "capacity": {}}
        for a, v in views.items():
            for (s, r), vec in v["arc_fusion"].items():
                x = vec.unsqueeze(0).float()
                ctx = (torch.tensor([arms.ridx[roles[s]]]), torch.tensor([arms.ridx[roles[r]]]))
                zi = arms.r1_arc_identity.transform(x, ctx)[0]
                zc = arms.r1_arc_capacity.transform(x, ctx)[0]
                out["z_arc_identity"][f"{s}->{r}"] = zi
                out["z_arc_capacity"][f"{s}->{r}"] = zc
                recv_acc["identity"].setdefault(r, []).append(zi)
                recv_acc["capacity"].setdefault(r, []).append(zc)
        for k, acc in recv_acc.items():
            for r, zs in acc.items():
                m = torch.stack(zs).mean(dim=0)
                out[f"z_recv_arc_{k}"][r] = m / (m.norm() + 1e-12)
    return out


def _compare(base: dict, other: dict, arcs_of_interest: list[str]) -> dict:
    """Per stage: which agents/arcs differ beyond tolerance."""
    rep = {}
    for stage in ("self", "neighbor", "global", "concat"):
        diffs = {a: _maxdiff(base["views"][a][stage], other["views"][a][stage]) for a in base["views"]}
        rep[stage] = {"changed_agents": sorted(a for a, d in diffs.items() if not _close(base["views"][a][stage], other["views"][a][stage])),
                      "max_abs_diff": max(diffs.values()) if diffs else 0.0}
    arc_d = {}
    for a in base["views"]:
        for key in set(base["views"][a]["arc_fusion"]) | set(other["views"][a]["arc_fusion"]):
            arc_d[f"{key[0]}->{key[1]}"] = _maxdiff(base["views"][a]["arc_fusion"].get(key), other["views"][a]["arc_fusion"].get(key))
    rep["arc_fusion"] = {"changed_arcs": sorted(k for k, d in arc_d.items() if d > ATOL), "max_abs_diff": max(arc_d.values()) if arc_d else 0.0,
                         "arcs_of_interest": {k: arc_d.get(k) for k in arcs_of_interest}}
    for stage in ("z_r0", "z_r1_identity_selfpair", "z_r1_capacity_selfpair", "z_arc_identity", "z_arc_capacity",
                  "z_recv_arc_identity", "z_recv_arc_capacity"):
        keys = set(base["stages"][stage]) | set(other["stages"][stage])
        d = {k: _maxdiff(base["stages"][stage].get(k), other["stages"][stage].get(k)) for k in keys}
        cos = {}
        for k in keys:
            u, w = base["stages"][stage].get(k), other["stages"][stage].get(k)
            if u is not None and w is not None:
                cos[k] = float(torch.dot(u, w) / (u.norm() * w.norm() + 1e-12))
        rep[stage] = {"changed": sorted(k for k, v in d.items() if v > ATOL), "max_abs_diff": max(d.values()) if d else 0.0,
                      "min_cosine": min(cos.values()) if cos else None}
    return rep


def trace_case(ep: dict, case: dict, emb: dict, kind: str) -> dict:
    """kind: same_role (fixture C) or cross_role (fixture B)."""
    roles = ep["roles"]
    cp = case["cp"]
    d1, d2 = case["delivery_ids"]
    r1, r2 = case["receivers"]
    text_of = {d["delivery_event_id"]: d["text"] for d in ep["deliveries"]}
    vectors = {}
    for d in ep["deliveries"]:
        if d["cp"] <= cp:
            vectors[d["source_utterance_id"]] = torch.tensor(np.asarray(emb[d["text"]], dtype=np.float32))
    manifest = build_role_manifest(ep["label"], ep["agent_ids"], [roles[a] for a in ep["agent_ids"]], "efd-v2")
    lookup = RoleLookup(manifest)
    ckpt = Checkpoint(kind="final_run")
    dim = int(next(iter(vectors.values())).shape[-1])
    arms = _Arms(dim)
    fixtures = {"A_original": None, "B_or_C_swap": {d1: r2, d2: r1}, "D_noop": None}
    results = {}
    for name, swap in fixtures.items():
        st, dt = _tables(ep, cp, swap)
        g = build_checkpoint_graph(st, dt, vectors, lookup, ckpt)
        views = _views(g)
        results[name] = {"views": views, "stages": _stage_outputs(views, arms, roles),
                         "deliveries_per_receiver_role": dict(g.deliveries_per_receiver_role),
                         "n_sources": len(st), "n_deliveries": len(dt)}
    sender = case["sender"]
    arcs = [f"{sender}->{r1}", f"{sender}->{r2}"]
    # role-pair sensitivity of the arc-level transform: the SAME source under the two role pairs (phi_b(u) vs phi_c(u))
    rp = {}
    with torch.no_grad():
        for tag, src in (("u", case["source_ids"][0]), ("v", case["source_ids"][1])):
            x = vectors[src].unsqueeze(0).float()
            outs = {}
            for arm_name, arm in (("identity", arms.r1_arc_identity), ("capacity", arms.r1_arc_capacity)):
                z1 = arm.transform(x, (torch.tensor([arms.ridx[roles[sender]]]), torch.tensor([arms.ridx[roles[r1]]])))[0]
                z2 = arm.transform(x, (torch.tensor([arms.ridx[roles[sender]]]), torch.tensor([arms.ridx[roles[r2]]])))[0]
                outs[arm_name] = {"cosine_between_role_pairs": float(torch.dot(z1, z2) / (z1.norm() * z2.norm() + 1e-12)),
                                  "max_abs_diff": _maxdiff(z1, z2), "distinguishable": not _close(z1, z2)}
            rp[tag] = outs
    role_pair_sensitivity = {"same_role_pair": roles[r1] == roles[r2], "per_source": rp,
                             "note": "identical role pairs (fixture C) cannot be distinguished by role-pair FiLM by construction; "
                                     "different role pairs (fixture B) are distinguishable only with non-identity FiLM parameters"}
    cmp_swap = _compare(results["A_original"], results["B_or_C_swap"], arcs)
    cmp_noop = _compare(results["A_original"], results["D_noop"], arcs)
    # input-level invariants
    inv = {
        "text_classifier_input_sender_cumulative_text": "IDENTICAL_BY_CONSTRUCTION (the sender's own source multiset is unchanged)",
        "receiver_role_delivery_counts_equal": results["A_original"]["deliveries_per_receiver_role"] == results["B_or_C_swap"]["deliveries_per_receiver_role"],
        "source_multiset_per_sender_equal": True,
        "topology_edges_used": "unchanged (both receivers are existing neighbours of the sender)",
    }
    first_loss = []
    for stage in ("self", "global", "z_r0", "z_r1_identity_selfpair", "z_r1_capacity_selfpair"):
        changed = cmp_swap[stage]["changed_agents"] if stage in ("self", "global") else cmp_swap[stage]["changed"]
        if sender not in changed:
            first_loss.append(stage)
    return {"fixture_kind": kind, "episode": ep["label"], "task_id": ep["task_id"], "sender": sender, "sender_role": roles[sender],
            "cp": cp, "receivers": [r1, r2], "receiver_roles": [roles[r1], roles[r2]], "delivery_ids": [d1, d2],
            "source_ids": case["source_ids"], "texts": [text_of[d1], text_of[d2]],
            "n_sources_at_cutoff": results["A_original"]["n_sources"], "n_deliveries_at_cutoff": results["A_original"]["n_deliveries"],
            "input_invariants": inv, "compare_swap_vs_original": cmp_swap, "compare_noop_vs_original": cmp_noop,
            "role_pair_sensitivity": role_pair_sensitivity,
            "sender_stages_unchanged_under_swap": first_loss,
            "receiver_stages_changed_under_swap": {st: cmp_swap[st]["changed_agents"] if st in ("self", "neighbor", "global", "concat") else cmp_swap[st]["changed"]
                                                    for st in ("neighbor", "concat", "z_r0", "z_r1_identity_selfpair", "z_r1_capacity_selfpair",
                                                               "z_recv_arc_identity", "z_recv_arc_capacity")},
            "s_sem": "UNAVAILABLE: no clean D_reference prototypes, no fitted g_theta/relation parameters",
            "trained_checkpoint": "NO_TRAINED_CHECKPOINT",
            "evidence_level": "representational capacity / wiring on real utterances with fixed, untrained parameters; not learned efficacy"}


__all__ = ["trace_case", "ATOL", "RTOL", "SEED"]
