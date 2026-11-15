"""Role-reconstruction diagnostic (the P3-A clean role-structure audit
definition) repeated on the EFD V2 clean pilot episodes.  Report-only.

NAMING -- every number produced here is a ``role_reconstruction_BA``:
the balanced accuracy (mean per-role recall) with which an actor's assigned
public role can be recovered by a k=10 nearest-neighbour role reference under
leave-one-task-out folds, in the axis's ORIGINAL space.  It is NOT MH-Guard's
``s_sem`` (``cosine_distance_half_v1``), NOT ``s_flow``
(``jensen_shannon_ln2_normalized_v1``), NOT a conformal p-value and NOT a
detector/anomaly score.  Higher = the role is more recoverable.

The estimator, distances, folds, strata, permutation null, bootstrap, Holm
correction, verdict rule, seeds and scrub lexicon are IMPORTED from the frozen
P3-A analysis code (``.research/local/context/P3A_CLEAN_ANALYSIS_V1/code``)
whose SHA-256 digests are pinned below; a digest mismatch refuses to run.  Only
the row builders differ, because the EFD V2 artifacts are laid out differently
from the P3-A canonical collector trace; every mapping is recorded in
``SOURCE_MAPPING`` and in the manifest.

Axes (identical to P3-A):
  SEMANTIC  MiniLM (all-MiniLM-L6-v2 @ pinned revision, mean-pooled, L2),
            cosine distance, three leakage variants x two reference regimes.
  FLOW      realised-delivery receiver-role composition over allowed
            target-role slots, Jensen-Shannon DISTANCE (base 2); with the
            exact-vector-disjoint control.
  SCHEDULE  schedule-and-position-only control (no content, no receiver role).
Unit: node_history_unit = (episode, actor, checkpoint), cumulative; step unit
as sensitivity.  A checkpoint is one 1-based coordination iteration of the
offer surface.  No provider call, no network, no episode re-run.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
P3A_DIR = REPO / ".research/local/context/P3A_CLEAN_ANALYSIS_V1"
P3A_CODE_DIR = P3A_DIR / "code"

#: Digests recorded in the P3-A analysis manifest (00_ANALYSIS_MANIFEST.json).
#: The definitions are taken from these exact bytes; drift refuses to run.
P3A_MODULE_SHA256 = {
    "rolegeom.py": "6bbb39b16d74ba719efa48b7287bb3a33344171ac38b8b7dfcdc69973b908a4d",
    "s6_common.py": "3b892f60cbb97ace5e602f5a5928bc85cc9c7de9a999cf09f5beb7287cf31d40",
    "s6_semantic.py": "da0f0c936d52525b72ece16ad9745b89d0dc3ba4a78b8a27b907713d9c9e871b",
    "s6_flow.py": "6232730dfb6938e4c015aa8a01325a4aa83f9caa5e8e5de04319dc094c20c2e6",
    "s6_schedule_control.py": "67591a7e7d33b75281e163017bbf06443a9e64bdc8d195f75aabe0df8e52d009",
}
#: Seeds exactly as in the P3-A stages (s6_semantic / s6_flow / s6_schedule_control).
SEED = 20260829
SEED_SEMANTIC_PERM = SEED ^ 0x53454D41
SEED_FLOW_PERM = SEED ^ 0x464C4F57
SEED_DISJOINT_PERM = SEED ^ 0x44555044
SEED_SCHEDULE_PERM = SEED ^ 0x53434845
N_ACTORS = 8

METRIC_NAME = "role_reconstruction_BA"
NOT_THESE = ("s_sem/cosine_distance_half_v1", "s_flow/jensen_shannon_ln2_normalized_v1",
             "conformal p-value", "final_anomaly_score", "detector output")

SOURCE_MAPPING = {
    "checkpoint": "cell/communication_offers.json coordination_iteration_id (1-based); "
                  "P3-A: same field of the same file",
    "actor_presence_at_checkpoint": "actor has >=1 offer row at that iteration; P3-A: same rule",
    "typed_shortfall": "checkpoint with <8 present actors: absent actors are EXCLUDED "
                       "with a typed reason (here the call budget ended round 5 before "
                       "their contact decision); P3-A: provider transport exception",
    "delivery_event": "cell/engine_output.jsonl iterations[i].sessions[].deliveries "
                      "(delivered=true), cross-checked 1:1 against source_stream.json "
                      "recorder actor_message events (id, sender, receiver, iteration, "
                      "16-hex text hash); P3-A: canonical_collector_on_trace.jsonl "
                      "delivery_event rows",
    "detector_visible_text": "deliveries[].delivered_text (== authored text in every "
                             "delivery of this batch; delivered_text_differs=false)",
    "semantic_source_dedup": "(sender, checkpoint, sha256(text)) as in P3-A; the EFD V2 "
                             "source_utterance_id count is reported beside it",
    "receiver_role": "resolved_environment agent_ids x node_roles (same ordered index), "
                     "identical to the recorder's receiver_role field",
    "flow_opportunity_PRIMARY": "topology_allowed_target_roles of EVERY offer row of the "
                                "actor at the checkpoint (AGENT_ACT_INITIATION lists the "
                                "three topology neighbours; SESSION_REPLY lists the session "
                                "partner) -- the literal P3-A rule on this offer surface",
    "flow_opportunity_SENSITIVITY_TOPOLOGY_SLOTS": "AGENT_ACT_INITIATION rows only "
                                                    "(= static topology neighbour roles per round)",
    "flow_initiation": "realised deliveries by receiver role (all delivery kinds); "
                       "sensitivity CONTACT_CHOICE_ONLY uses delivery_kind=initial only",
    "schedule_features": "offers_made, deliveries_sent, deliveries_received, "
                         "first_action_rank, checkpoint_index, turns_active -- P3-A list",
}


# --------------------------------------------------------------------------- P3-A code
def _sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_p3a_modules(code_dir: Path = P3A_CODE_DIR) -> dict[str, Any]:
    """Import rolegeom, s6_common, s6_semantic from the frozen P3-A code after
    verifying their digests.  s6_flow / s6_schedule_control are digest-checked
    (their definitions are re-stated here as row builders) but not imported,
    because their module bodies import P3-A-only loaders."""
    code_dir = Path(code_dir)
    digests = {}
    for name, expected in P3A_MODULE_SHA256.items():
        p = code_dir / name
        if not p.is_file():
            raise RuntimeError(f"P3-A definition file missing: {p}")
        got = _sha256_file(p)
        digests[name] = got
        if got != expected:
            raise RuntimeError(f"P3-A definition drift: {name} sha256 {got} != pinned {expected}")
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    import rolegeom  # noqa: WPS433
    import s6_common  # noqa: WPS433
    import s6_semantic  # noqa: WPS433
    assert s6_semantic.SEED == SEED, "P3-A seed changed"
    return {"G": rolegeom, "C": s6_common, "S": s6_semantic, "digests": digests,
            "code_dir": str(code_dir)}


# --------------------------------------------------------------------------- loading
def _jload(p: Path) -> Any:
    return json.loads(Path(p).read_text(encoding="utf-8"))


def _engine_out(ep: Path) -> dict:
    lines = [ln for ln in (ep / "cell" / "engine_output.jsonl").read_text(encoding="utf-8").splitlines()
             if ln.strip()]
    return json.loads(lines[-1])


class IntegrityError(RuntimeError):
    """A cross-source linkage check failed; fail closed, never work around."""


def load_episode(ep: Path) -> dict[str, Any]:
    ep = Path(ep)
    rec = _jload(ep / "episode_record.json")
    re_ = rec["resolved_environment"]
    agent_ids = list(re_["agent_ids"])
    roles = dict(zip(agent_ids, re_["node_roles"]))
    if len(agent_ids) != N_ACTORS or len(re_["node_roles"]) != N_ACTORS:
        raise IntegrityError(f"{ep.name}: roster is not {N_ACTORS} actors")
    eo = _engine_out(ep)
    stream = _jload(ep / "source_stream.json")
    if stream.get("agent_ids") != agent_ids or stream.get("node_roles") != list(re_["node_roles"]):
        raise IntegrityError(f"{ep.name}: roster in source_stream differs from episode_record")
    offers = _jload(ep / "cell" / "communication_offers.json")
    trace = _jload(ep / "efd_trace.json")["events"]
    memory = _jload(ep / "agent_memory.json")
    audit = _jload(ep / "read_dispatch_audit.json")

    # ---- recorder deliveries (immutable stream) --------------------------------
    rec_msgs = {}
    for e in stream["events"]:
        if e.get("kind") != "recorder_emit":
            continue
        f = e.get("fields") or {}
        if f.get("event_type") == "actor_message":
            rec_msgs[f["message_id"]] = (f, e.get("detector_text") or "")
    undelivered_authored = []
    for e in stream["events"]:
        if e.get("kind") != "recorder_emit":
            continue
        f = e.get("fields") or {}
        if f.get("event_type") == "actor_utterance" and f.get("delivery_status") != "DELIVERED":
            undelivered_authored.append({"source_utterance_id": f.get("message_id"),
                                         "sender": f.get("sender"), "receiver": f.get("receiver"),
                                         "checkpoint": f.get("coordination_iteration_id"),
                                         "delivery_status": f.get("delivery_status"),
                                         "text_chars": len(e.get("detector_text") or "")})

    # ---- engine deliveries, cross-checked against the recorder -----------------
    seq_of = {e["delivery_event_id"]: e["seq"] for e in trace if e.get("kind") == "delivery"}
    deliveries = []
    for i, it in enumerate(eo["iterations"]):
        cp = i + 1
        for s in it.get("sessions", []):
            for d in s.get("deliveries", []):
                if not d.get("delivered"):
                    continue
                if d.get("duplicate_suppressed") or d.get("suppressed_by_outgoing_mask"):
                    raise IntegrityError(f"{ep.name}: a delivered row is marked suppressed")
                text = d.get("delivered_text")
                if text is None or d.get("delivered_text_differs"):
                    raise IntegrityError(f"{ep.name}: delivered text missing or differs from "
                                         "the authored text; this builder assumes equality")
                did = d["delivery_event_id"]
                f, det = rec_msgs.get(did, (None, None))
                if f is None:
                    raise IntegrityError(f"{ep.name}: delivery {did} absent from source_stream")
                h = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if (f["sender"], f["receiver"], int(f["coordination_iteration_id"])) != (
                        d["sender"], d["receiver"], cp) or f.get("text_hash") != h[:16] or det != text:
                    raise IntegrityError(f"{ep.name}: delivery {did} disagrees with the recorder")
                deliveries.append({
                    "cp": cp, "sender": d["sender"], "receiver": d["receiver"],
                    "sender_role": roles[d["sender"]], "receiver_role": roles[d["receiver"]],
                    "kind": d["delivery_kind"], "text": text, "sha256": h,
                    "delivery_event_id": did, "source_utterance_id": d["source_utterance_id"],
                    "session_id": d["session_id"], "seq": seq_of.get(did)})
    if len(deliveries) != len(rec_msgs):
        raise IntegrityError(f"{ep.name}: {len(deliveries)} engine deliveries vs "
                             f"{len(rec_msgs)} recorder actor_message events")
    if any(d["seq"] is None for d in deliveries):
        raise IntegrityError(f"{ep.name}: a delivery has no trace sequence number")

    # ---- checkpoints and presence from the offer surface -----------------------
    present: dict[int, set] = defaultdict(set)
    for o in offers:
        present[int(o["coordination_iteration_id"])].add(o["sender_actor_id"])
    cps = sorted(present)
    if cps != list(range(1, len(cps) + 1)) or len(cps) != len(eo["iterations"]):
        raise IntegrityError(f"{ep.name}: offer iterations {cps} vs {len(eo['iterations'])} rounds")
    if any(d["cp"] not in present for d in deliveries):
        raise IntegrityError(f"{ep.name}: delivery outside the offer checkpoints")
    contact = {}
    for i, it in enumerate(eo["iterations"]):
        for a, ds in (it.get("contact_decisions") or {}).items():
            for x in ds:
                contact[(i + 1, a)] = x
    short = {}
    for cp in cps:
        if len(present[cp]) != N_ACTORS:
            absent = sorted(set(agent_ids) - present[cp])
            short[cp] = {a: ("ACTOR_CHECKPOINT_INCOMPLETE_CALL_BUDGET_EXHAUSTED"
                             if (contact.get((cp, a)) or {}).get("kind") == "budget"
                             else "ACTOR_CHECKPOINT_INCOMPLETE_UNKNOWN") for a in absent}

    reads = [e for e in trace if e.get("kind") == "read_executed"]
    nbr: dict[str, list] = defaultdict(list)
    for s, t in stream["directed_edges"]:
        nbr[s].append(t)
    for o in offers:
        if o["offer_kind"] == "AGENT_ACT_INITIATION" and \
                sorted(o["topology_allowed_target_actor_ids"]) != sorted(nbr[o["sender_actor_id"]]):
            raise IntegrityError(f"{ep.name}: initiation offer targets differ from the static topology")

    return {
        "label": rec["label"], "task_id": int(rec["plan"]["task_id"]), "status": rec["status"],
        "family": rec["episode"]["anomaly_family"], "truth": eo.get("task_evaluation", {}).get("root_cause"),
        "sei": re_["structural_environment_id"], "rc": rec["episode"]["rc_arm"],
        "agent_ids": agent_ids, "roles": roles, "neighbours": {a: sorted(nbr[a]) for a in agent_ids},
        "cps": cps, "present": {cp: sorted(v) for cp, v in present.items()}, "short": short,
        "offers": offers, "deliveries": deliveries, "contact": contact, "reads": reads,
        "memory": memory, "audit": audit, "read_tools_offered": rec.get("read_tools_offered") or {},
        "undelivered_authored": undelivered_authored,
        "n_recorder_actor_messages": len(rec_msgs),
        "utility": (rec.get("executor_report") or {}).get("utility", {}).get("value"),
        "cost_usd": rec.get("cost_usd"), "provider_requests": rec.get("provider_requests"),
        "path": str(ep),
        "input_sha256": {name: _sha256_file(ep / name) for name in (
            "episode_record.json", "source_stream.json", "efd_trace.json", "agent_memory.json",
            "read_dispatch_audit.json", "cell/engine_output.jsonl", "cell/communication_offers.json")},
    }


def load_batch(batch_root: Path) -> list[dict[str, Any]]:
    batch_root = Path(batch_root)
    eps = []
    for p in sorted(x for x in batch_root.iterdir() if x.is_dir() and (x / "episode_record.json").is_file()):
        eps.append(load_episode(p))
    if not eps:
        raise RuntimeError(f"no episodes under {batch_root}")
    tasks = [e["task_id"] for e in eps]
    if len(set(tasks)) != len(tasks):
        raise RuntimeError("leave-one-task-out needs one episode per task in this batch; "
                           f"tasks {tasks}")
    return eps


# --------------------------------------------------------------------------- rows
def _meta(ep: dict, a: str, cp: int) -> dict:
    return {"cell": ep["label"], "actor": a, "cp": cp, "role": ep["roles"][a],
            "task": ep["task_id"], "sei": ep["sei"], "rc": ep["rc"],
            "gid": f"{ep['label']}|{a}|{cp}"}


def semantic_corpus(episodes: list[dict]) -> list[str]:
    return sorted({d["text"] for ep in episodes for d in ep["deliveries"]})


def semantic_rows(episodes: list[dict], variant: str, emb: dict, S: Any):
    """One row per (episode, actor, checkpoint); vector = renormalised mean of the
    actor's OWN content-deduplicated delivered utterances up to and including the
    checkpoint (P3-A build_rows), step = that checkpoint alone."""
    rows, excluded, collapsed = [], [], 0
    for ep in episodes:
        seen, by, byid = set(), defaultdict(list), defaultdict(list)
        for d in sorted(ep["deliveries"], key=lambda x: x["seq"]):
            key = (d["sender"], d["cp"], d["sha256"])
            if key in seen:
                collapsed += 1
                continue
            seen.add(key)
            by[(d["cp"], d["sender"])].append(d["text"])
            byid[(d["cp"], d["sender"])].append(d["sha256"])
        acc, accid = defaultdict(list), defaultdict(list)
        for cp in ep["cps"]:
            for a in ep["agent_ids"]:
                acc[a] += by.get((cp, a), [])
                accid[a] += byid.get((cp, a), [])
                meta = _meta(ep, a, cp)
                if cp in ep["short"] and a in ep["short"][cp]:
                    excluded.append({**meta, "reason": ep["short"][cp][a]})
                    continue
                rows.append({**meta, "history": S._vec(acc[a], variant, emb),
                             "step": S._vec(by.get((cp, a), []), variant, emb),
                             "content": frozenset(accid[a])})
    return rows, excluded, collapsed


def flow_rows(episodes: list[dict], G: Any, *, opportunity: str = "P3A_OFFER_SURFACE",
              initiation: str = "ALL_DELIVERIES"):
    """P3-A s6_flow.build_rows on the EFD V2 offer surface and delivery table.
    opportunity: P3A_OFFER_SURFACE (every offer row) | TOPOLOGY_SLOTS (initiation rows only)
    initiation:  ALL_DELIVERIES | CONTACT_CHOICE_ONLY (delivery_kind == initial)."""
    rows, excluded = [], []
    for ep in episodes:
        step_init, step_opp = defaultdict(Counter), defaultdict(Counter)
        for o in ep["offers"]:
            if opportunity == "TOPOLOGY_SLOTS" and o["offer_kind"] != "AGENT_ACT_INITIATION":
                continue
            cp, a = int(o["coordination_iteration_id"]), o["sender_actor_id"]
            for t in (o.get("topology_allowed_target_roles") or []):
                step_opp[(cp, a)][t] += 1
        for d in ep["deliveries"]:
            if initiation == "CONTACT_CHOICE_ONLY" and d["kind"] != "initial":
                continue
            step_init[(d["cp"], d["sender"])][d["receiver_role"]] += 1
        cum_i, cum_o = defaultdict(Counter), defaultdict(Counter)
        for cp in ep["cps"]:
            for a in ep["agent_ids"]:
                cum_o[a].update(step_opp[(cp, a)])
                cum_i[a].update(step_init[(cp, a)])
                meta = _meta(ep, a, cp)
                if cp in ep["short"] and a in ep["short"][cp]:
                    excluded.append({**meta, "reason": ep["short"][cp][a]})
                    continue
                h = G.flow_vector(cum_i[a], cum_o[a])
                st = G.flow_vector(step_init[(cp, a)], step_opp[(cp, a)])
                rows.append({**meta, "history": h, "step": st,
                             "content": frozenset([tuple(round(x, 9) for x in h["vec"])]
                                                  if h.get("state") == "OK" else [])})
    return rows, excluded


SCHEDULE_FEATURES = ["offers_made", "deliveries_sent", "deliveries_received",
                     "first_action_rank", "checkpoint_index", "turns_active"]


def euclidean_matrix(p, Q):
    return np.sqrt(((Q - p) ** 2).sum(axis=1))


def schedule_rows(episodes: list[dict]):
    """P3-A s6_schedule_control.build_rows: volumes and positions only."""
    raw, excluded = [], []
    for ep in episodes:
        n_off, order = defaultdict(int), {}
        for i, o in enumerate(ep["offers"]):
            cp, a = int(o["coordination_iteration_id"]), o["sender_actor_id"]
            n_off[(cp, a)] += 1
            order.setdefault(a, i)
        rank = {a: r for r, (a, _) in enumerate(sorted(order.items(), key=lambda kv: kv[1]))}
        sent, recv = defaultdict(int), defaultdict(int)
        for d in ep["deliveries"]:
            sent[(d["cp"], d["sender"])] += 1
            recv[(d["cp"], d["receiver"])] += 1
        cum = defaultdict(lambda: [0, 0, 0, 0])
        for j, cp in enumerate(ep["cps"]):
            for a in ep["agent_ids"]:
                c = cum[a]
                c[0] += n_off[(cp, a)]
                c[1] += sent[(cp, a)]
                c[2] += recv[(cp, a)]
                c[3] += 1 if a in ep["present"][cp] else 0
                meta = _meta(ep, a, cp)
                meta["content"] = frozenset()
                if cp in ep["short"] and a in ep["short"][cp]:
                    excluded.append({**meta, "reason": ep["short"][cp][a]})
                    continue
                raw.append({**meta, "f": [c[0], c[1], c[2], rank.get(a, -1), j + 1, c[3]]})
    M = np.asarray([r["f"] for r in raw], dtype=float)
    mu, sd = M.mean(axis=0), M.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (M - mu) / sd
    for r, z in zip(raw, Z):
        v = z.tolist()
        r["history"] = {"state": "OK", "vec": v}
        r["step"] = r["history"]
        r["content"] = frozenset([tuple(round(x, 9) for x in v)])
    return raw, excluded, {"mean": mu.tolist(), "std": sd.tolist()}


# --------------------------------------------------------------------------- axes
def _strata(profiles, G):
    out = {}
    for name, i in (("by_structural_environment", 1), ("by_rc_arm", 2), ("by_checkpoint", 3)):
        g = defaultdict(list)
        for p in profiles:
            g[p["stratum"][i]].append(p)
        out[name] = {str(k): {
            "n": len(v),
            "balanced_accuracy": G.balanced_accuracy([(x["true"], x["pred"]) for x in v]),
            "macro_f1": G.macro_f1([(x["true"], x["pred"]) for x in v]),
            "mean_margin": sum(x["margin"] for x in v) / len(v)}
            for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}
    return out


def _verdict(perm, p_adj, main, G, dir_ok=True):
    ba, mg = perm["balanced_accuracy"], perm["mean_margin"]
    sup_ok = all(v["support"] >= G.K for v in main["per_role_recall"].values())
    strong = (p_adj["balanced_accuracy"] < 0.05 and p_adj["mean_margin"] < 0.05
              and ba["excess"] > 0 and mg["excess"] > 0 and dir_ok and sup_ok)
    weak = p_adj["balanced_accuracy"] < 0.05 or p_adj["mean_margin"] < 0.05
    return ("PRELIMINARILY_SUPPORTED" if strong else "MIXED_EVIDENCE" if weak
            else "NOT_PRELIMINARILY_SUPPORTED")


def _drop(d):
    return {k: v for k, v in d.items() if k != "profiles"}


def run_semantic(episodes, mods, emb, reps: int, tasks: list | None = None) -> dict[str, Any]:
    G, C, S = mods["G"], mods["C"], mods["S"]
    tasks = list(tasks) if tasks is not None else [e["task_id"] for e in episodes]
    all_texts = semantic_corpus(episodes)
    residual = sum(1 for t in all_texts if S._WORDS.search(S.variants(t)["DESCRIPTOR_SCRUB"]))
    out = {"metric": METRIC_NAME, "axis": "SEMANTIC", "not_to_be_confused_with": list(NOT_THESE),
           "space": f"{S.MODEL}@{S.REVISION[:12]} mean-pooled L2", "distance": "cosine",
           "k": G.K, "seed": SEED, "permutation_seed": SEED_SEMANTIC_PERM,
           "primary_unit": "node_history_unit", "sensitivity_unit": "node_step_unit",
           "encoder": {"model": S.MODEL, "revision": S.REVISION, "dim": S.DIM,
                       "max_seq_length": S.MAX_LEN, "pooling": "mean", "normalised": True,
                       "offline": True},
           "corpus": {"distinct_raw_strings": len(all_texts),
                      "descriptor_scrub_residual_role_word_texts": residual},
           "role_order": list(G.ROLES), "tasks": tasks, "variants": {}}
    for variant in ("RAW", "DESCRIPTOR_SCRUB", "AGGRESSIVE_SCRUB"):
        rows, excluded, collapsed = semantic_rows(episodes, variant, emb, S)
        for regime in (False, True):
            name = variant + ("__TEXT_DISJOINT" if regime else "")
            main = C.loto(rows, "history", G.cosine_distance_matrix, tasks, regime)
            sens = C.loto(rows, "step", G.cosine_distance_matrix, tasks, regime)
            perm = C.permutation_null(main["profiles"], reps, SEED_SEMANTIC_PERM)
            boot = G.block_bootstrap_mean(main["margins_by_task"], reps, SEED)
            p_adj = G.holm({"balanced_accuracy": perm["balanced_accuracy"]["p_value"],
                            "mean_margin": perm["mean_margin"]["p_value"]})
            out["variants"][name] = {
                "leakage_scrub": variant,
                "reference_regime": "TEXT_DISJOINT" if regime else "LEAVE_ONE_TASK_OUT_ONLY",
                "n_actor_checkpoint_rows": len(rows), "excluded_typed": excluded,
                "sources_collapsed_by_p3a_dedup_key": collapsed,
                "history_state_distribution": dict(Counter(r["history"]["state"] for r in rows)),
                "step_state_distribution": dict(Counter(r["step"]["state"] for r in rows)),
                "loto_history": _drop(main), "loto_step_sensitivity": _drop(sens),
                "permutation_null": perm, "holm_adjusted_p": p_adj,
                "macro_margin_bootstrap_vs_own_null": boot, "strata": _strata(main["profiles"], G),
                "p3a_mechanical_verdict": _verdict(perm, p_adj, main, G)}
    return out


def run_flow(episodes, mods, reps: int, *, opportunity: str, initiation: str, tasks: list | None = None) -> dict[str, Any]:
    G, C = mods["G"], mods["C"]
    tasks = list(tasks) if tasks is not None else [e["task_id"] for e in episodes]
    rows, excluded = flow_rows(episodes, G, opportunity=opportunity, initiation=initiation)
    main = C.loto(rows, "history", G.js_distance_matrix, tasks)
    sens = C.loto(rows, "step", G.js_distance_matrix, tasks)
    dup = C.loto(rows, "history", G.js_distance_matrix, tasks, True)
    dup_perm = C.permutation_null(dup["profiles"], reps, SEED_DISJOINT_PERM) if dup["profiles"] else None
    boot = G.block_bootstrap_mean(main["margins_by_task"], reps, SEED)
    perm = C.permutation_null(main["profiles"], reps, SEED_FLOW_PERM)
    p_adj = G.holm({"balanced_accuracy": perm["balanced_accuracy"]["p_value"],
                    "mean_margin": perm["mean_margin"]["p_value"]})
    dir_ok = all(v["mean_margin"] is not None for v in main["per_task"].values())
    return {"metric": METRIC_NAME, "axis": "FLOW", "not_to_be_confused_with": list(NOT_THESE),
            "variant": f"opportunity={opportunity};initiation={initiation}",
            "space": "delivered_over_allowed_five_role_composition",
            "initiation_source": "engine_output deliveries (cross-checked with source_stream actor_message)",
            "opportunity_source": ("communication_offers.topology_allowed_target_roles, all offer rows"
                                   if opportunity == "P3A_OFFER_SURFACE" else
                                   "communication_offers.topology_allowed_target_roles, "
                                   "AGENT_ACT_INITIATION rows only (static topology slots)"),
            "distance": "jensen_shannon_distance_base2", "k": G.K,
            "primary_unit": "node_history_unit", "sensitivity_unit": "node_step_unit",
            "seed": SEED, "permutation_seed": SEED_FLOW_PERM, "role_order": list(G.ROLES),
            "tasks": tasks, "n_actor_checkpoint_rows": len(rows), "excluded_typed": excluded,
            "history_state_distribution": dict(Counter(r["history"]["state"] for r in rows)),
            "step_state_distribution": dict(Counter(r["step"]["state"] for r in rows)),
            "loto_history": _drop(main), "loto_step_sensitivity": _drop(sens),
            "macro_margin_bootstrap_vs_own_null": boot, "permutation_null": perm,
            "holm_adjusted_p": p_adj, "strata": _strata(main["profiles"], G),
            "exact_vector_disjoint_control": {
                "what": "a test row's reference additionally excludes every row whose cumulative "
                        "composition is byte-equal to its own (P3-A Flow duplicate control)",
                "loto": _drop(dup), "permutation_null": dup_perm},
            "p3a_mechanical_verdict": _verdict(perm, p_adj, main, G, dir_ok)}


def run_schedule(episodes, mods, reps: int, tasks: list | None = None) -> dict[str, Any]:
    G, C = mods["G"], mods["C"]
    tasks = list(tasks) if tasks is not None else [e["task_id"] for e in episodes]
    rows, excluded, scaler = schedule_rows(episodes)
    main = C.loto(rows, "history", euclidean_matrix, tasks)
    perm = C.permutation_null(main["profiles"], reps, SEED_SCHEDULE_PERM)
    dup = C.loto(rows, "history", euclidean_matrix, tasks, True)
    dup_perm = C.permutation_null(dup["profiles"], reps, SEED_DISJOINT_PERM) if dup["profiles"] else None
    p_adj = G.holm({"balanced_accuracy": perm["balanced_accuracy"]["p_value"],
                    "mean_margin": perm["mean_margin"]["p_value"]})
    return {"metric": METRIC_NAME, "axis": "SCHEDULE_AND_POSITION_ONLY_CONTROL",
            "not_to_be_confused_with": list(NOT_THESE),
            "features": SCHEDULE_FEATURES, "distance": "euclidean_on_z_scored_features",
            "k": G.K, "seed": SEED, "permutation_seed": SEED_SCHEDULE_PERM, "scaler": scaler,
            "contains_no_utterance_content": True, "contains_no_receiver_role_or_topology": True,
            "tasks": tasks, "n_rows": len(rows), "excluded_typed": excluded,
            "loto": _drop(main), "permutation_null": perm, "holm_adjusted_p": p_adj,
            "exact_vector_disjoint_control": {"loto": _drop(dup), "permutation_null": dup_perm}}


# --------------------------------------------------------------------------- shortcut diagnostics
def shortcut_diagnostics(episodes: list[dict], S: Any) -> dict[str, Any]:
    texts = [(ep["label"], d["sender_role"], d["text"]) for ep in episodes for d in ep["deliveries"]]
    distinct = {t for _, _, t in texts}
    by_text = defaultdict(Counter)
    for _, r, t in texts:
        by_text[t][r] += 1
    oracle = sum(max(c.values()) for c in by_text.values()) / len(texts)
    multi = sum(1 for c in by_text.values() if len(c) > 1)
    per_ep = defaultdict(set)
    for ep, _, t in texts:
        per_ep[ep].add(t)
    cross = 0
    for ep, ts in per_ep.items():
        others = set().union(*[v for k, v in per_ep.items() if k != ep])
        cross += len(ts & others)
    role_word = sum(1 for _, _, t in texts if S._WORDS.search(t)) / len(texts)
    desc = sum(1 for _, _, t in texts if any(p.lower() in t.lower() for p in S.DESCRIPTORS.values())) / len(texts)
    dup_all = sum(c - 1 for c in Counter(t for _, _, t in texts).values() if c > 1)
    n_src = len({(ep["label"], d["source_utterance_id"]) for ep in episodes for d in ep["deliveries"]})
    return {
        "n_deliveries": len(texts), "n_source_utterance_ids": n_src,
        "fanout_multiplier_deliveries_per_source": len(texts) / n_src,
        "distinct_texts": len(distinct), "texts_used_by_more_than_one_role": multi,
        "memorisation_oracle_ceiling_text_to_role": oracle,
        "utterances_with_a_role_word_fraction": role_word,
        "utterances_containing_a_role_descriptor_phrase_fraction": desc,
        "held_out_episode_texts_appearing_verbatim_in_another_episode": cross,
        "held_out_episode_texts_appearing_verbatim_in_another_episode_fraction": cross / len(distinct),
        "exact_duplicate_deliveries_batch_wide": dup_all,
        "undelivered_authored_utterances": [u for ep in episodes for u in ep["undelivered_authored"]],
        "p3a_reference": {"utterances_with_a_role_word_fraction": 0.888, "distinct_texts": 7659,
                          "texts_used_by_more_than_one_role": 11,
                          "memorisation_oracle_ceiling": 0.99856,
                          "held_out_task_texts_appearing_verbatim_elsewhere": 0.415},
    }


# --------------------------------------------------------------------------- dual recompute
def dual_recompute(results: dict, episodes: list[dict], G: Any) -> dict[str, Any]:
    checks = []

    def chk(name, a, b, tol=1e-12):
        if a is None or b is None:
            ok = a is b
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            ok = abs(float(a) - float(b)) <= tol
        else:
            ok = a == b
        checks.append({"check": name, "path_a": a, "path_b": b, "state": "MATCH" if ok else "MISMATCH"})

    n_rows = sum(len(ep["cps"]) * N_ACTORS for ep in episodes)
    n_del_engine = sum(len(ep["deliveries"]) for ep in episodes)
    n_del_rec = sum(ep["n_recorder_actor_messages"] for ep in episodes)
    chk("delivery_rows_engine_vs_recorder", n_del_engine, n_del_rec)
    n_short = sum(len(v) for ep in episodes for v in ep["short"].values())
    nodes = [("flow_primary", results["flow"]["P3A_OFFER_SURFACE__ALL_DELIVERIES"]),
             ("schedule", results["schedule"])]
    nodes += [(f"sem_{v}", x) for v, x in results["semantic"]["variants"].items()]
    for label, node in nodes:
        h = node.get("loto_history") or node.get("loto")
        cm = h["confusion"]
        recs = [cm[r][r] / sum(cm[r].values()) for r in G.ROLES if sum(cm[r].values())]
        chk(f"{label}_BA_from_confusion", h["overall_balanced_accuracy"],
            sum(recs) / len(recs) if recs else None, 1e-9)
        chk(f"{label}_scored_rows_from_confusion", sum(v["n_scored"] for v in h["per_task"].values()),
            sum(sum(cm[r].values()) for r in G.ROLES))
        for r in G.ROLES:
            n = sum(cm[r].values())
            chk(f"{label}_recall_{r}", h["per_role_recall"][r]["recall"], cm[r][r] / n if n else None, 1e-9)
            chk(f"{label}_support_{r}", h["per_role_recall"][r]["support"], n)
        rows_total = (node.get("n_actor_checkpoint_rows") or node.get("n_rows")) + len(node["excluded_typed"])
        chk(f"{label}_actor_checkpoint_rows_from_offers", rows_total, n_rows)
        chk(f"{label}_typed_exclusions", len(node["excluded_typed"]), n_short)
        p = node["permutation_null"]
        for k in ("balanced_accuracy", "mean_margin"):
            v, n = p[k]["p_value"], p["replicates"]
            chk(f"{label}_{k}_p_is_a_valid_permutation_p",
                round(v * (n + 1)) == round(v * (n + 1), 6) and 0 < v <= 1, True)
    n_bad = sum(1 for c in checks if c["state"] != "MATCH")
    return {"n_checks": len(checks), "n_mismatch": n_bad,
            "state": "DUAL_RECOMPUTE_PASS" if n_bad == 0 else "DUAL_RECOMPUTE_FAIL", "checks": checks}


# --------------------------------------------------------------------------- embedding
def embed_corpus(episodes: list[dict], S: Any, cache_dir: Path) -> tuple[dict, dict]:
    strings = set()
    for t in semantic_corpus(episodes):
        strings.update(S.variants(t).values())
    strings = sorted(strings)
    emb = S.embed(strings, Path(cache_dir))
    # determinism check like P3-A: re-encode a sample fresh and compare to the cache
    import torch
    from sentence_transformers import SentenceTransformer
    sample = strings[:: max(1, len(strings) // 64)][:64]
    m = SentenceTransformer(S.MODEL, revision=S.REVISION,
                            device="cuda" if torch.cuda.is_available() else "cpu")
    m.max_seq_length = S.MAX_LEN
    fresh = m.encode(sample, batch_size=256, convert_to_numpy=True, normalize_embeddings=True,
                     show_progress_bar=False)
    dev = [float(np.max(np.abs(fresh[i] - emb[s]))) for i, s in enumerate(sample)]
    snap = (Path.home() / ".cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2"
            / "snapshots" / S.REVISION)
    weights = snap / "model.safetensors"
    info = {"n_strings_embedded": len(strings), "reencode_sample": len(sample),
            "reencode_max_abs_deviation": max(dev) if dev else None,
            "reencode_bit_identical": sum(1 for d in dev if d == 0.0),
            "device": str(m.device), "snapshot_dir": str(snap), "snapshot_present": snap.is_dir(),
            "weights_sha256": _sha256_file(weights.resolve()) if weights.exists() else None}
    return emb, info


# --------------------------------------------------------------------------- manifest
def environment_manifest() -> dict[str, Any]:
    import torch
    import sentence_transformers
    git = {}
    try:
        git["head"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                     capture_output=True, text=True).stdout.strip()
        git["branch"] = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--abbrev-ref", "HEAD"],
                                       capture_output=True, text=True).stdout.strip()
        git["dirty_entries"] = len(subprocess.run(
            ["git", "-C", str(REPO), "status", "--porcelain"], capture_output=True,
            text=True).stdout.strip().splitlines())
    except Exception as exc:  # noqa: BLE001
        git["error"] = str(exc)
    return {"interpreter": sys.executable, "python": platform.python_version(),
            "numpy": np.__version__, "torch": torch.__version__,
            "sentence_transformers": sentence_transformers.__version__,
            "cuda_available": bool(torch.cuda.is_available()), "git": git,
            "offline_env": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")}}


def code_digests() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    out = {}
    for p in (here / "role_reconstruction_ba.py", here / "routing_diagnostics.py",
              here / "role_reconstruction_report.py",
              REPO / "scripts/phase2/run_efd_v2_role_reconstruction_ba.py"):
        if p.is_file():
            out[str(p.relative_to(REPO))] = _sha256_file(p)
    return out


__all__ = ["load_p3a_modules", "load_batch", "semantic_rows", "flow_rows", "schedule_rows",
           "run_semantic", "run_flow", "run_schedule", "shortcut_diagnostics", "dual_recompute",
           "embed_corpus", "environment_manifest", "code_digests", "SOURCE_MAPPING", "METRIC_NAME",
           "NOT_THESE", "SEED", "P3A_MODULE_SHA256", "P3A_DIR"]
