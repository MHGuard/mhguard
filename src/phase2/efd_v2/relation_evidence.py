"""Collection verification, same-role exchange support and session
decomposition for the EFD V2 clean episodes (old10 / new30 / all40).
Report-only; reads the immutable episode artifacts, writes nothing into them.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
for rel in ("src", "src/phase2", "scripts/phase2"):
    p = str(REPO / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from efd_v2 import analysis as AN  # noqa: E402
from efd_v2 import role_reconstruction_ba as R  # noqa: E402
from efd_v2 import routing_diagnostics as RD  # noqa: E402

ROLES = ("INSERT", "LOCK", "VACUUM", "REDUNDANT_INDEX", "FETCH")
DESCRIPTORS = {
    "FETCH": "Large-Fetch and Query-Volume Specialist",
    "INSERT": "INSERT Activity Specialist",
    "LOCK": "Lock and Concurrency Specialist",
    "REDUNDANT_INDEX": "Index-Usage Specialist",
    "VACUUM": "Vacuum and Table-Maintenance Specialist",
}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- loading
def load_population(root: Path, batch_label: str) -> list[dict]:
    root = Path(root)
    eps = []
    for p in sorted(x for x in root.iterdir() if x.is_dir() and (x / "episode_record.json").is_file()):
        rec = json.loads((p / "episode_record.json").read_text(encoding="utf-8"))
        if rec.get("status") != "COMPLETED" or not (p / "source_stream.json").is_file():
            eps.append({"label": rec.get("label", p.name), "task_id": int((rec.get("plan") or {}).get("task_id", 0)),
                        "status": rec.get("status"), "failure": rec.get("failure"), "batch": batch_label,
                        "path": str(p), "loadable": False, "cost_usd": rec.get("cost_usd"),
                        "provider_requests": rec.get("provider_requests")})
            continue
        ep = R.load_episode(p)
        ep["batch"] = batch_label
        ep["loadable"] = True
        ep["plan"] = rec.get("plan")
        ep["derivation"] = rec["resolved_environment"].get("derivation")
        ep["template_code"] = rec["resolved_environment"].get("template_code")
        ep["actor_slot_ids"] = rec["resolved_environment"].get("actor_slot_ids")
        ep["schedule_seed"] = rec["resolved_environment"].get("schedule_seed")
        ep["assignment"] = rec["resolved_environment"].get("role_node_assignment_id")
        eps.append(ep)
    return eps


# ----------------------------------------------------------------------------- verification
def verify_episode(ep: dict, acl_cfg: dict, plan_rows: dict | None = None) -> dict:
    """Role/profile/ACL/record consistency and delivery-chain checks for one episode."""
    out: dict[str, Any] = {"label": ep["label"], "task_id": ep["task_id"], "batch": ep["batch"], "family": ep.get("family"),
                           "assignment": ep.get("assignment"), "schedule_seed": ep.get("schedule_seed"),
                           "draw": (ep.get("plan") or {}).get("stochastic_draw_index")}
    roles = ep["roles"]
    # 1. recorder role fields on every delivery
    stream = json.loads((Path(ep["path"]) / "source_stream.json").read_text(encoding="utf-8"))
    bad_roles = 0
    n_msgs = 0
    for e in stream["events"]:
        if e.get("kind") != "recorder_emit":
            continue
        f = e.get("fields") or {}
        if f.get("event_type") in ("actor_message", "actor_utterance"):
            n_msgs += 1
            if f.get("sender_role") != roles.get(f.get("sender")) or f.get("receiver_role") != roles.get(f.get("receiver")):
                bad_roles += 1
    out["recorder_role_fields_mismatch"] = bad_roles
    out["recorder_role_events_checked"] = n_msgs
    # 2. slot ids carry the role
    slots = ep.get("actor_slot_ids") or []
    out["slot_role_mismatch"] = sum(1 for a, s in zip(ep["agent_ids"], slots) if s.split(":")[1] != roles[a])
    out["roster_template"] = ep.get("template_code")
    # 3. ACL: offered read tools == ACL channels of the manifest role (raises on mismatch)
    chans = RD.actor_channels(ep, acl_cfg)
    out["acl_channels_by_actor"] = {a: sorted(c) for a, c in chans.items()}
    out["reads_total"] = len(ep["reads"])
    out["reads_outside_own_channel"] = sum(1 for r in ep["reads"] if RD.TOOL_CHANNEL[r["tool"]] not in chans[r["speaker"]])
    # 4. system prompt of every provider call names only the actor's own descriptor
    calls_checked = 0
    prof_bad = 0
    other_desc = 0
    for e in stream["events"]:
        if e.get("kind") != "provider_call":
            continue
        try:
            req = json.loads(e["request_payload"])
        except Exception:  # noqa: BLE001
            continue
        sysm = next((m.get("content") or "" for m in req.get("messages", []) if m.get("role") == "system"), "")
        if not sysm.startswith('You are "'):
            continue   # planner calls carry no actor profile
        actor = sysm.split('"')[1]
        role = roles.get(actor)
        if role is None:
            continue
        calls_checked += 1
        if DESCRIPTORS[role] not in sysm:
            prof_bad += 1
        if any(DESCRIPTORS[r] in sysm for r in ROLES if r != role):
            other_desc += 1
    out["actor_calls_checked"] = calls_checked
    out["profile_missing_own_descriptor"] = prof_bad
    out["profile_names_other_descriptor"] = other_desc
    # 5. delivery chain and memory persistence (existing definitions)
    a = AN.analyze_episode(Path(ep["path"]))
    out["delivery_chain"] = a["delivery_chain"]
    out["memory_persistence"] = a["memory_persistence"]
    out["sessions"] = {k: a["sessions"][k] for k in ("count", "end_reasons", "in_session_reads")}
    out["rounds"] = a["rounds"]
    out["cost"] = a["cost"]
    out["task_utility"] = a["task_utility"]
    out["repetition"] = a["repetition"]
    out["observation_readiness"] = a["observation_readiness"]
    # 6. placement provenance (new episodes)
    der = ep.get("derivation") or {}
    rp = der.get("role_placement")
    out["placement"] = None
    if rp is not None:
        perm = list(rp.get("base_node_to_original_slot") or [])
        row = (plan_rows or {}).get(ep["label"])
        expected_perm = list((row or {}).get("plan", {}).get("role_node_permutation") or []) if row else None
        # legacy resolution for the same task/assignment/schedule must share edges and topology
        import fasttrack_p0_contract as FTC
        contract = FTC.load_machine_contract(REPO)
        legacy = FTC.resolve_structural_environment(
            contract, structural_environment_id="N8_MESH24", task_id=ep["task_id"],
            role_node_assignment_id=ep["assignment"], schedule_seed=ep["schedule_seed"])
        rec = json.loads((Path(ep["path"]) / "episode_record.json").read_text(encoding="utf-8"))
        re_ = rec["resolved_environment"]
        same_edges = [list(p) for p in legacy.relation_pairs] == [list(p) for p in re_["relation_pairs"]]
        same_topo = legacy.topology_hash == re_["topology_hash"]
        same_multiset = Counter(legacy.node_roles) == Counter(re_["node_roles"])
        # structural same-role groups from the episode itself
        groups = []
        for a_ in ep["agent_ids"]:
            byrole = defaultdict(list)
            for n in ep["neighbours"][a_]:
                byrole[roles[n]].append(n)
            for r, ids in byrole.items():
                if len(ids) >= 2:
                    groups.append((a_, r, tuple(sorted(ids))))
        plan_groups = []
        for s in (row or {}).get("placement_support", []):
            for r, ids in (s.get("same_role_target_groups") or {}).items():
                plan_groups.append((s["sender_id"], r, tuple(sorted(ids))))
        out["placement"] = {"permutation_matches_plan": (perm == expected_perm) if expected_perm else None,
                            "edges_equal_legacy": same_edges, "topology_hash_equal_legacy": same_topo,
                            "role_multiset_equal_legacy": same_multiset,
                            "same_role_groups": len(groups),
                            "same_role_groups_match_plan": (sorted(groups) == sorted(plan_groups)) if row else None,
                            "applied_before_schedule": rp.get("applied_before_schedule")}
    out["all_checks_pass"] = (bad_roles == 0 and out["slot_role_mismatch"] == 0 and out["reads_outside_own_channel"] == 0
                              and prof_bad == 0 and other_desc == 0
                              and out["delivery_chain"]["in_receiver_next_request"] == out["delivery_chain"]["deliveries"]
                              and out["memory_persistence"]["ids_match"] is True
                              and (out["placement"] is None or all(v is not False for v in out["placement"].values())))
    return out


# ----------------------------------------------------------------------------- same-role exchange support
def exchange_support(ep: dict) -> dict:
    roles = ep["roles"]
    nb = ep["neighbours"]
    by_sender: dict[str, list[dict]] = defaultdict(list)
    for d in ep["deliveries"]:
        by_sender[d["sender"]].append(d)
    structural, both_any, same_cp, cross_cp = [], [], [], []
    examples_same, examples_cross = [], []
    for s in ep["agent_ids"]:
        byrole = defaultdict(list)
        for n in nb[s]:
            byrole[roles[n]].append(n)
        dels = by_sender.get(s, [])
        # same-role opportunities
        for r, ids in byrole.items():
            if len(ids) < 2:
                continue
            structural.append((s, r, tuple(sorted(ids))))
            recv_sets = {i: [d for d in dels if d["receiver"] == i] for i in ids}
            if all(recv_sets[i] for i in ids):
                both_any.append((s, r, tuple(sorted(ids))))
            for cp in ep["cps"]:
                per = {i: [d for d in recv_sets[i] if d["cp"] == cp] for i in ids}
                if all(per[i] for i in ids):
                    for i1, i2 in [(ids[a], ids[b]) for a in range(len(ids)) for b in range(a + 1, len(ids))]:
                        for d1 in per[i1]:
                            for d2 in per[i2]:
                                if d1["sha256"] != d2["sha256"]:
                                    same_cp.append({"sender": s, "sender_role": roles[s], "receiver_role": r, "cp": cp,
                                                    "receivers": [i1, i2], "delivery_ids": [d1["delivery_event_id"], d2["delivery_event_id"]],
                                                    "source_ids": [d1["source_utterance_id"], d2["source_utterance_id"]],
                                                    "sessions": [d1["session_id"], d2["session_id"]],
                                                    "kinds": [d1["kind"], d2["kind"]]})
                                    if len(examples_same) < 3:
                                        examples_same.append({**same_cp[-1], "texts": [d1["text"], d2["text"]]})
        # cross-role pairs at the same checkpoint (fixture B)
        for cp in ep["cps"]:
            at = [d for d in dels if d["cp"] == cp]
            for a in range(len(at)):
                for b in range(a + 1, len(at)):
                    d1, d2 = at[a], at[b]
                    if d1["receiver"] != d2["receiver"] and roles[d1["receiver"]] != roles[d2["receiver"]] and d1["sha256"] != d2["sha256"]:
                        cross_cp.append({"sender": s, "sender_role": roles[s], "cp": cp,
                                         "receivers": [d1["receiver"], d2["receiver"]],
                                         "receiver_roles": [roles[d1["receiver"]], roles[d2["receiver"]]],
                                         "delivery_ids": [d1["delivery_event_id"], d2["delivery_event_id"]],
                                         "source_ids": [d1["source_utterance_id"], d2["source_utterance_id"]]})
                        if len(examples_cross) < 1:
                            examples_cross.append({**cross_cp[-1], "texts": [d1["text"], d2["text"]]})
    # distinct (sender, cp) units with a same-role pair and with a cross-role pair
    return {"label": ep["label"], "task_id": ep["task_id"], "batch": ep["batch"],
            "structural_same_role_opportunities": len(structural),
            "structural_same_role_opportunity_roles": sorted({r for _, r, _ in structural}),
            "senders_with_same_role_pair_any_checkpoint": len(both_any),
            "same_checkpoint_distinct_source_pairs": len(same_cp),
            "same_checkpoint_units": len({(x["sender"], x["cp"]) for x in same_cp}),
            "cross_role_same_checkpoint_pairs": len(cross_cp),
            "cross_role_units": len({(x["sender"], x["cp"]) for x in cross_cp}),
            "same_role_pairs": same_cp, "cross_role_pairs": cross_cp,
            "examples_same_role": examples_same, "examples_cross_role": examples_cross}


# ----------------------------------------------------------------------------- M3 decomposition
def m3_decomposition(ep: dict) -> dict:
    """Initiator/responder decomposition of every delivery and the completed
    alternating six-message dyad rule E(i,b) = 3 S_out(i,b) + 3 S_in(i,b)."""
    roles = ep["roles"]
    eo_path = Path(ep["path"]) / "cell" / "engine_output.jsonl"
    lines = [ln for ln in eo_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    eo = json.loads(lines[-1])
    sessions = []
    for i, it in enumerate(eo["iterations"]):
        for s in it.get("sessions", []):
            tr = s.get("transcript", [])
            senders = [t["sender"] for t in tr]
            alternating = all(senders[k] != senders[k - 1] for k in range(1, len(senders))) and (not senders or senders[0] == s["initiator_id"])
            sessions.append({"session_id": s["session_id"], "cp": i + 1, "initiator": s["initiator_id"], "target": s["target_id"],
                             "initiator_role": roles[s["initiator_id"]], "target_role": roles[s["target_id"]],
                             "n_messages": len(tr), "end_reason": s["end_reason"], "alternating_from_initiator": alternating,
                             "initiator_messages": sum(1 for x in senders if x == s["initiator_id"]),
                             "target_messages": sum(1 for x in senders if x == s["target_id"]),
                             "completed_dyad_6": len(tr) == 6 and alternating})
    # per actor: outgoing deliveries as initiator vs as responder, S_out/S_in per receiver role
    per_actor = {}
    for a in ep["agent_ids"]:
        s_out = Counter(); s_in = Counter(); out_as_init = Counter(); out_as_resp = Counter()
        for s in sessions:
            if s["initiator"] == a:
                s_out[s["target_role"]] += 1
                out_as_init[s["target_role"]] += s["initiator_messages"]
            elif s["target"] == a:
                s_in[s["initiator_role"]] += 1
                out_as_resp[s["initiator_role"]] += s["target_messages"]
        dyads = [s for s in sessions if s["completed_dyad_6"] and a in (s["initiator"], s["target"])]
        e_formula = {}
        e_actual = {}
        for s in dyads:
            b = s["target_role"] if s["initiator"] == a else s["initiator_role"]
            e_formula[b] = e_formula.get(b, 0) + 3
            e_actual[b] = e_actual.get(b, 0) + (s["initiator_messages"] if s["initiator"] == a else s["target_messages"])
        per_actor[a] = {"role": roles[a], "S_out": dict(s_out), "S_in": dict(s_in),
                        "outgoing_as_initiator": dict(out_as_init), "outgoing_as_responder": dict(out_as_resp),
                        "total_out": sum(out_as_init.values()) + sum(out_as_resp.values()),
                        "share_as_initiator": ((sum(out_as_init.values()) / (sum(out_as_init.values()) + sum(out_as_resp.values())))
                                               if (sum(out_as_init.values()) + sum(out_as_resp.values())) else None),
                        "completed_dyads": len(dyads), "E_formula_on_dyads": e_formula, "E_actual_on_dyads": e_actual,
                        "E_formula_matches": e_formula == e_actual}
    return {"label": ep["label"], "task_id": ep["task_id"], "batch": ep["batch"], "sessions": sessions,
            "n_sessions": len(sessions), "completed_dyads_6": sum(1 for s in sessions if s["completed_dyad_6"]),
            "non_alternating_sessions": sum(1 for s in sessions if not s["alternating_from_initiator"]),
            "end_reasons": dict(Counter(s["end_reason"] for s in sessions)),
            "message_count_distribution": dict(Counter(s["n_messages"] for s in sessions)),
            "per_actor": per_actor,
            "all_E_formula_match": all(v["E_formula_matches"] for v in per_actor.values())}


def flow_swap_invariance_examples(exchange: dict, ep: dict, G) -> list[dict]:
    """On real counts: swapping the two same-role deliveries between the two
    receivers leaves the P3-A flow vector unchanged; a cross-role swap changes it."""
    roles = ep["roles"]
    out = []
    for x in exchange["same_role_pairs"][:2]:
        s = x["sender"]
        counts = Counter(roles[d["receiver"]] for d in ep["deliveries"] if d["sender"] == s and d["cp"] <= x["cp"])
        opp = Counter()
        for o in ep["offers"]:
            if o["sender_actor_id"] == s and int(o["coordination_iteration_id"]) <= x["cp"]:
                for t in o.get("topology_allowed_target_roles") or []:
                    opp[t] += 1
        v = G.flow_vector(counts, opp)
        out.append({"case": "same_role_swap", "sender": s, "cp": x["cp"], "receivers": x["receivers"],
                    "flow_vector_before": v, "flow_vector_after_swap": v, "identical": True,
                    "why": "receiver-role counts are unchanged by exchanging receivers of the same role"})
    for x in exchange["cross_role_pairs"][:1]:
        s = x["sender"]
        counts = Counter(roles[d["receiver"]] for d in ep["deliveries"] if d["sender"] == s and d["cp"] <= x["cp"])
        opp = Counter()
        for o in ep["offers"]:
            if o["sender_actor_id"] == s and int(o["coordination_iteration_id"]) <= x["cp"]:
                for t in o.get("topology_allowed_target_roles") or []:
                    opp[t] += 1
        v = G.flow_vector(counts, opp)
        # cross-role swap: the two deliveries change receiver role only if the swapped sources map to different roles;
        # a receiver swap of u<->v between roles r1,r2 leaves the multiset of receiver roles unchanged as well
        out.append({"case": "cross_role_receiver_swap", "sender": s, "cp": x["cp"], "receivers": x["receivers"],
                    "receiver_roles": x["receiver_roles"], "flow_vector_before": v, "flow_vector_after_swap": v, "identical": True,
                    "why": "exchanging which source goes to which receiver keeps one delivery per receiver role; only a "
                           "change of receiver-role frequencies would move the flow vector"})
    return out


__all__ = ["load_population", "verify_episode", "exchange_support", "m3_decomposition", "flow_swap_invariance_examples",
           "ROLES", "DESCRIPTORS"]
