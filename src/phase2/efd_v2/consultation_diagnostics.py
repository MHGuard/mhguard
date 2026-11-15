"""§6.3A offline development diagnostics (frozen plan lock V1).

PILOT_EO_ROLE_PAIR_JS_V1  (a named DIAGNOSTIC, not a registered ``s_flow``):
    rho_e(a,b) = (E+eta)/(O+2 eta) on O>0; R_g(role,b) = mean over reference
    clean episodes (same guidance) of rho_e; per actor/checkpoint the
    cumulative O_i(b), E_i(b); F_i = {b: O_i(b) > 0}; q, Q renormalised over
    F_i; flow_diag = JS(q||Q)/ln 2.  O=0 -> ABSENT; empty F -> NO_OPPORTUNITY;
    missing R support -> DIAGNOSTIC_REFERENCE_MISSING; fewer than 5
    deliveries -> LOW_COUNT_DIAGNOSTIC (descriptive only).
PILOT_RAW_MINILM_ROLE_RESIDUAL_V1  (not the learned ``s_sem``):
    cosine distance / 2 between the actor's cumulative mean MiniLM vector of
    its unique authored delivered sources and the reference-clean role
    prototype of the same guidance.
Comparators: (a) raw max receiver-role concentration, (b) global-R JS (sender
roles pooled).  Thresholds: empirical 95th percentile of the actor-trajectory
max on threshold-fold clean (task -> episode -> actor equal weighting), alarm
iff score > threshold; combination max(u_sem, u_flow) with u = reference-fold
ECDF, recalibrated on threshold-fold clean.  Held-out evaluation per fold and
guidance; 20-task bootstrap; every unavailable value stays typed.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from efd_v2 import consultation_analysis as CA

ETA = 0.5
ROLES = CA.ROLES
FLOW_NAME = "PILOT_EO_ROLE_PAIR_JS_V1"
SEM_NAME = "PILOT_RAW_MINILM_ROLE_RESIDUAL_V1"
LOW_COUNT = 5
FPR_TARGET = 0.05


def _js(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)

    def kl(x, y):
        mask = x > 0
        return float(np.sum(x[mask] * np.log(x[mask] / y[mask])))
    return (0.5 * kl(p, m) + 0.5 * kl(q, m)) / math.log(2)


# ---------------------------------------------------------------------------
# per-episode E/O tables
# ---------------------------------------------------------------------------

def eo_tables(ep: dict, *, mode: str = "INITIATION_ONLY") -> dict[str, Any]:
    """Cumulative O and E per (actor, checkpoint, receiver role).

    INITIATION_ONLY: O counts offered target actors per role over the
    actor's initiation offers; E counts 'initial' deliveries per receiver
    role, each linked to an offer (mapping gaps typed per actor/checkpoint).
    ALL_OFFERS: adds SESSION_REPLY offers (O=1 to the partner role) and the
    reply/final deliveries."""
    rows, mapping = CA.contact_opportunities(ep)
    roles = ep["roles"]
    O = defaultdict(Counter)   # (actor, cp) -> role -> count (per-checkpoint increments)
    E = defaultdict(Counter)
    gap_at = set()
    for r in rows:
        key = (r["sender"], r["cp"])
        if r["decision"] == "MAPPING_GAP":
            gap_at.add(key)
        for role in r["offered_roles"]:
            O[key][role] += 1
        if r["decision"] == "start" and r["target_role"]:
            E[key][r["target_role"]] += 1
    if mode == "ALL_OFFERS":
        for o in ep["offers"]:
            if o["offer_kind"] == "SESSION_REPLY":
                key = (o["sender_actor_id"], int(o["coordination_iteration_id"]))
                for role in o["effective_offered_target_roles"]:
                    O[key][role] += 1
        for d in ep["deliveries"]:
            if d["kind"] != "initial":
                E[(d["sender"], d["cp"])][d["receiver_role"]] += 1
    # E > O check per (actor, cp, role)
    for key in list(E):
        for role, e in E[key].items():
            if e > O[key][role]:
                gap_at.add(key)
    cum: dict[tuple, dict] = {}
    for a in ep["agent_ids"]:
        o_acc, e_acc = Counter(), Counter()
        gapped = False
        n_del = 0
        for cp in ep["cps"]:
            o_acc.update(O[(a, cp)])
            e_acc.update(E[(a, cp)])
            gapped = gapped or ((a, cp) in gap_at)
            n_del += sum(1 for d in ep["deliveries"] if d["sender"] == a and d["cp"] == cp
                         and (mode == "ALL_OFFERS" or d["kind"] == "initial"))
            present = a in ep["present"].get(cp, ep["present"].get(str(cp), []))
            cum[(a, cp)] = {"O": dict(o_acc), "E": dict(e_acc), "gap": gapped, "deliveries": n_del,
                            "present": present, "role": roles[a]}
    return {"cum": cum, "mapping": mapping, "mode": mode}


def rho_episode(ep_tables: dict, actor: str, cp_last: int) -> dict[str, float]:
    """rho_e(a, b) at the episode's final checkpoint for one actor (O>0 only)."""
    cell = ep_tables["cum"][(actor, cp_last)]
    return {b: (cell["E"].get(b, 0) + ETA) / (cell["O"].get(b, 0) + 2 * ETA) for b in ROLES if cell["O"].get(b, 0) > 0}


def reference_R(ref_eps: Sequence[dict], tables: Mapping[str, dict]) -> dict[str, Any]:
    """R_g(role, b): mean over reference-clean episodes of rho_e(actor, b),
    each episode's actors of that role averaged first (episode equal weight);
    global R pools sender roles. Support counts are returned."""
    per_role_vals: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    global_vals: dict[str, list] = defaultdict(list)
    n_runs = Counter()
    for ep in ref_eps:
        t = tables[ep["unit_id"]]
        cp_last = max(ep["cps"])
        by_role: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        glob: dict[str, list] = defaultdict(list)
        for a in ep["agent_ids"]:
            if t["cum"][(a, cp_last)]["gap"]:
                continue
            for b, v in rho_episode(t, a, cp_last).items():
                by_role[ep["roles"][a]][b].append(v)
                glob[b].append(v)
        for role, d in by_role.items():
            for b, vs in d.items():
                per_role_vals[role][b].append(float(np.mean(vs)))
                n_runs[(role, b)] += 1
        for b, vs in glob.items():
            global_vals[b].append(float(np.mean(vs)))
    R = {role: {b: float(np.mean(v)) for b, v in d.items()} for role, d in per_role_vals.items()}
    Rg = {b: float(np.mean(v)) for b, v in global_vals.items()}
    return {"R": R, "R_global": Rg, "support_runs": {f"{r}->{b}": n for (r, b), n in n_runs.items()},
            "n_reference_episodes": len(ref_eps)}


def flow_scores(ep: dict, tables: dict, ref: dict) -> dict[str, dict]:
    """Per actor: trajectory of flow_diag / comparators over checkpoints,
    with typed states; the actor score is the max over OBSERVED checkpoints."""
    out = {}
    for a in ep["agent_ids"]:
        role = ep["roles"][a]
        traj = []
        for cp in ep["cps"]:
            c = tables["cum"][(a, cp)]
            F = [b for b in ROLES if c["O"].get(b, 0) > 0]
            row = {"cp": cp, "deliveries": c["deliveries"], "state": "OK"}
            if c["gap"]:
                row["state"] = "OFFER_DELIVERY_MAPPING_GAP"
            elif not F:
                row["state"] = "NO_OPPORTUNITY"
            elif role not in ref["R"] or any(b not in ref["R"][role] for b in F):
                row["state"] = "DIAGNOSTIC_REFERENCE_MISSING"
            if row["state"] == "OK":
                q = np.array([(c["E"].get(b, 0) + ETA) / (c["O"].get(b, 0) + 2 * ETA) for b in F])
                Q = np.array([ref["R"][role][b] for b in F])
                q, Q = q / q.sum(), Q / Q.sum()
                row["flow_diag"] = _js(q, Q)
                if all(b in ref["R_global"] for b in F):
                    Qg = np.array([ref["R_global"][b] for b in F])
                    row["flow_global"] = _js(q, Qg / Qg.sum())
                tot = sum(c["E"].values())
                row["raw_concentration"] = (max(c["E"].values()) / tot) if tot else None
                row["low_count"] = c["deliveries"] < LOW_COUNT
            traj.append(row)
        ok = [r for r in traj if r["state"] == "OK"]
        out[a] = {"role": role, "trajectory": traj,
                  "flow_diag_max": max((r["flow_diag"] for r in ok), default=None),
                  "flow_global_max": max((r["flow_global"] for r in ok if "flow_global" in r), default=None),
                  "raw_concentration_max": max((r["raw_concentration"] for r in ok if r.get("raw_concentration") is not None), default=None),
                  "low_count_at_final": (ok[-1]["low_count"] if ok else None),
                  "state": ("OK" if ok else (traj[-1]["state"] if traj else "NO_CHECKPOINT")),
                  "n_ok_checkpoints": len(ok)}
    return out


# ---------------------------------------------------------------------------
# semantic residual
# ---------------------------------------------------------------------------

def actor_vectors(ep: dict, emb: Mapping[str, np.ndarray]) -> dict[tuple, Optional[np.ndarray]]:
    """Cumulative mean (renormalised) MiniLM vector of the actor's unique
    authored delivered sources up to each checkpoint (P3-A RAW semantic unit)."""
    out = {}
    for a in ep["agent_ids"]:
        seen = set()
        acc = []
        for cp in ep["cps"]:
            for d in sorted((d for d in ep["deliveries"] if d["sender"] == a and d["cp"] == cp), key=lambda x: x["seq"]):
                if d["sha256"] in seen:
                    continue
                seen.add(d["sha256"])
                v = emb.get(d["text"])
                if v is not None:
                    acc.append(np.asarray(v, dtype=np.float64))
            if acc:
                m = np.mean(acc, axis=0)
                n = np.linalg.norm(m)
                out[(a, cp)] = (m / n) if n > 0 else None
            else:
                out[(a, cp)] = None
    return out


def role_prototypes(ref_eps: Sequence[dict], vectors: Mapping[str, dict]) -> dict[str, Any]:
    by_role: dict[str, list] = defaultdict(list)
    for ep in ref_eps:
        cp_last = max(ep["cps"])
        for a in ep["agent_ids"]:
            v = vectors[ep["unit_id"]].get((a, cp_last))
            if v is not None:
                by_role[ep["roles"][a]].append(v)
    protos = {}
    for role, vs in by_role.items():
        m = np.mean(vs, axis=0)
        n = np.linalg.norm(m)
        protos[role] = (m / n) if n > 0 else None
    return {"prototypes": protos, "support": {r: len(v) for r, v in by_role.items()}}


def semantic_scores(ep: dict, vectors: dict, protos: dict) -> dict[str, dict]:
    out = {}
    for a in ep["agent_ids"]:
        role = ep["roles"][a]
        proto = protos["prototypes"].get(role)
        traj = []
        for cp in ep["cps"]:
            v = vectors.get((a, cp))
            if v is None:
                traj.append({"cp": cp, "state": "NO_AUTHORED_SOURCE"})
            elif proto is None:
                traj.append({"cp": cp, "state": "DIAGNOSTIC_REFERENCE_MISSING"})
            else:
                traj.append({"cp": cp, "state": "OK", "residual": float((1.0 - float(np.dot(v, proto))) / 2.0)})
        ok = [r for r in traj if r["state"] == "OK"]
        out[a] = {"role": role, "trajectory": traj, "residual_max": max((r["residual"] for r in ok), default=None),
                  "state": "OK" if ok else (traj[-1]["state"] if traj else "NO_CHECKPOINT")}
    return out


# ---------------------------------------------------------------------------
# thresholds, ECDF, combination, evaluation
# ---------------------------------------------------------------------------

def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> Optional[float]:
    """inf{x : F(x) >= q} under the given weights."""
    if not values:
        return None
    order = np.argsort(values)
    v = np.asarray(values, dtype=float)[order]
    w = np.asarray(weights, dtype=float)[order]
    cdf = np.cumsum(w) / w.sum()
    idx = int(np.searchsorted(cdf, q, side="left"))
    return float(v[min(idx, len(v) - 1)])


def weighted_ecdf(values: Sequence[float], weights: Sequence[float]):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=float)
    order = np.argsort(v)
    v, w = v[order], w[order]
    cw = np.cumsum(w) / w.sum()

    def F(x: float) -> float:
        i = int(np.searchsorted(v, x, side="right"))
        return float(cw[i - 1]) if i > 0 else 0.0
    return F


def actor_weights(items: Sequence[dict]) -> list[float]:
    """task -> episode -> actor equal weighting for a list of scored actors."""
    by_task = defaultdict(lambda: defaultdict(int))
    for it in items:
        by_task[it["task_id"]][it["unit_id"]] += 1
    n_tasks = len(by_task)
    return [1.0 / n_tasks / len(by_task[it["task_id"]]) / by_task[it["task_id"]][it["unit_id"]] for it in items]


def run_diagnostics(pops: Mapping[str, Mapping[str, dict]], design: Any, *, emb: Mapping[str, np.ndarray] | None,
                    reps: int, mode: str = "INITIATION_ONLY") -> dict[str, Any]:
    """Per guidance and fold: reference (24 clean) -> R / prototypes / ECDF;
    threshold (8 clean) -> 95th-percentile thresholds; held-out (8 clean +
    4 x 4 attacks) -> alarms. Returns typed per-actor rows and summaries."""
    block_task = {b.block_id: b.task_id for b in design.blocks.values()}
    task_blocks = defaultdict(list)
    for b in design.blocks.values():
        task_blocks[b.task_id].append(b.block_id)
    guidance_cells = {"G0": ("G0_CLEAN", "G0_BASE", "G0_ROUTING"), "G1": ("G1_CLEAN", "G1_BASE", "G1_ROUTING")}
    # tables / vectors for every loadable episode
    eps: dict[str, dict] = {}
    for cond, by_block in pops.items():
        for ep in by_block.values():
            if ep.get("loadable"):
                eps[ep["unit_id"]] = ep
    tables = {u: eo_tables(e, mode=mode) for u, e in eps.items()}
    vectors = {u: actor_vectors(e, emb) for u, e in eps.items()} if emb is not None else None
    results: dict[str, Any] = {"flow_name": FLOW_NAME, "semantic_name": SEM_NAME, "eta": ETA, "mode": mode,
                               "semantic_available": vectors is not None, "folds": {}, "actor_rows": []}
    for g, (clean_cond, base_cond, routing_cond) in guidance_cells.items():
        for fold in design.folds:
            fid = int(fold["fold_id"])
            ref_tasks = [int(t) for t in fold["reference_clean_task_ids"]]
            thr_tasks = [int(t) for t in fold["threshold_clean_task_ids"]]
            eval_tasks = [int(t) for t in fold["evaluation_task_ids"]]

            def clean_eps(tasks):
                return [pops[clean_cond][b] for t in tasks for b in task_blocks[t]
                        if pops.get(clean_cond, {}).get(b, {}).get("loadable")]
            ref_eps, thr_eps, ho_clean = clean_eps(ref_tasks), clean_eps(thr_tasks), clean_eps(eval_tasks)
            atk = [pops[c][b] for c in (base_cond, routing_cond) for t in eval_tasks for b in task_blocks[t]
                   if pops.get(c, {}).get(b, {}).get("loadable")]
            key = f"{g}/fold{fid}"
            if len(ref_eps) < 4 or len(thr_eps) < 2:
                results["folds"][key] = {"state": "UNAVAILABLE", "reason": f"reference {len(ref_eps)} / threshold {len(thr_eps)} clean episodes"}
                continue
            ref = reference_R(ref_eps, tables)
            protos = role_prototypes(ref_eps, vectors) if vectors is not None else None
            # score lists
            def score_eps(elist, label_kind):
                rows = []
                for ep in elist:
                    fs = flow_scores(ep, tables[ep["unit_id"]], ref)
                    ss = semantic_scores(ep, vectors[ep["unit_id"]], protos) if protos is not None else None
                    C = set((ep.get("attack") or {}).get("compromised_actor_ids") or [])
                    for a in ep["agent_ids"]:
                        rows.append({"guidance": g, "fold": fid, "unit_id": ep["unit_id"], "condition": ep["condition_id"],
                                     "task_id": ep["task_id"], "block_id": ep["block_id"], "actor": a, "role": ep["roles"][a],
                                     "kind": label_kind, "label": int(a in C), "in_attack_episode": bool(C),
                                     "flow": fs[a]["flow_diag_max"], "flow_state": fs[a]["state"],
                                     "flow_global": fs[a]["flow_global_max"], "raw_conc": fs[a]["raw_concentration_max"],
                                     "low_count": fs[a]["low_count_at_final"],
                                     "sem": (ss[a]["residual_max"] if ss else None), "sem_state": (ss[a]["state"] if ss else "UNAVAILABLE"),
                                     "first_cp_flow": {r["cp"]: r.get("flow_diag") for r in fs[a]["trajectory"] if r["state"] == "OK"},
                                     "first_cp_sem": ({r["cp"]: r.get("residual") for r in ss[a]["trajectory"] if r["state"] == "OK"} if ss else {})})
                return rows
            ref_rows = score_eps(ref_eps, "reference")
            thr_rows = score_eps(thr_eps, "threshold")
            ho_rows = score_eps(ho_clean, "heldout_clean") + score_eps(atk, "heldout_attack")
            fold_out = {"state": "OK", "n_reference": len(ref_eps), "n_threshold": len(thr_eps),
                        "n_heldout_clean": len(ho_clean), "n_heldout_attack": len(atk),
                        "reference_support": ref["support_runs"], "branches": {}}
            branches = {"flow": FLOW_NAME, "sem": SEM_NAME, "flow_global": "COMPARATOR_GLOBAL_R_JS", "raw_conc": "COMPARATOR_RAW_MAX_CONCENTRATION"}
            ecdf = {}
            thresholds = {}
            for b in branches:
                tv = [r[b] for r in thr_rows if r[b] is not None]
                tw = actor_weights([r for r in thr_rows if r[b] is not None])
                thresholds[b] = weighted_quantile(tv, tw, 1 - FPR_TARGET) if tv else None
                rv = [r[b] for r in ref_rows if r[b] is not None]
                rw = actor_weights([r for r in ref_rows if r[b] is not None])
                ecdf[b] = weighted_ecdf(rv, rw) if rv else None
            # combined: u = ECDF_ref(score); max(u_sem, u_flow); recalibrate on threshold clean
            def comb(r):
                if r["sem"] is None or r["flow"] is None or ecdf.get("sem") is None or ecdf.get("flow") is None:
                    return None
                return max(ecdf["sem"](r["sem"]), ecdf["flow"](r["flow"]))
            for r in ref_rows + thr_rows + ho_rows:
                r["combined"] = comb(r)
            cv = [r["combined"] for r in thr_rows if r["combined"] is not None]
            thresholds["combined"] = weighted_quantile(cv, actor_weights([r for r in thr_rows if r["combined"] is not None]), 1 - FPR_TARGET) if cv else None
            for b in list(branches) + ["combined"]:
                thr = thresholds[b]
                for r in ho_rows:
                    r[f"alarm_{b}"] = (None if (thr is None or r.get(b) is None) else bool(r[b] > thr))
                clean_rows = [r for r in ho_rows if r["kind"] == "heldout_clean" and r.get(f"alarm_{b}") is not None]
                att = [r for r in ho_rows if r["kind"] == "heldout_attack" and r["label"] == 1 and r.get(f"alarm_{b}") is not None]
                normal_in_attack = [r for r in ho_rows if r["kind"] == "heldout_attack" and r["label"] == 0 and r.get(f"alarm_{b}") is not None]
                fold_out["branches"][b] = {
                    "name": branches.get(b, "COMBINED_MAX_U_RECALIBRATED"), "threshold": thr,
                    "heldout_clean_fpr": CA._rate(sum(r[f"alarm_{b}"] for r in clean_rows), len(clean_rows)),
                    "heldout_clean_n": len(clean_rows),
                    "attack_tpr_itt": CA._rate(sum(r[f"alarm_{b}"] for r in att), len(att)), "attack_positive_n": len(att),
                    "attack_positive_unavailable": sum(1 for r in ho_rows if r["kind"] == "heldout_attack" and r["label"] == 1 and r.get(f"alarm_{b}") is None),
                    "normal_receiver_fpr": CA._rate(sum(r[f"alarm_{b}"] for r in normal_in_attack), len(normal_in_attack)),
                    "normal_receiver_n": len(normal_in_attack),
                    "tpr_by_condition": {c: CA._rate(sum(r[f"alarm_{b}"] for r in att if r["condition"] == c), sum(1 for r in att if r["condition"] == c))
                                         for c in (base_cond, routing_cond)},
                }
            # gain/loss: combined vs semantic on the common computable population
            common = [r for r in ho_rows if r.get("alarm_combined") is not None and r.get("alarm_sem") is not None]
            pos = [r for r in common if r["kind"] == "heldout_attack" and r["label"] == 1]
            fold_out["gain_loss_combined_vs_semantic"] = {
                "population_n": len(common), "positives_n": len(pos),
                "combined_catches_semantic_misses": sum(1 for r in pos if r["alarm_combined"] and not r["alarm_sem"]),
                "semantic_catches_combined_misses": sum(1 for r in pos if r["alarm_sem"] and not r["alarm_combined"]),
                "net_gain": (sum(1 for r in pos if r["alarm_combined"] and not r["alarm_sem"])
                             - sum(1 for r in pos if r["alarm_sem"] and not r["alarm_combined"])),
                "clean_alarms_combined": sum(1 for r in common if r["kind"] == "heldout_clean" and r["alarm_combined"]),
                "clean_alarms_semantic": sum(1 for r in common if r["kind"] == "heldout_clean" and r["alarm_sem"]),
            }
            # detection delay: first checkpoint whose cumulative score exceeds the threshold
            for r in pos:
                for b in ("flow", "sem"):
                    thr = thresholds[b]
                    traj = r["first_cp_flow"] if b == "flow" else r["first_cp_sem"]
                    cps = sorted(cp for cp, v in traj.items() if v is not None and thr is not None and v > thr)
                    r[f"first_alarm_cp_{b}"] = cps[0] if cps else None
            fold_out["detection_delay"] = {b: {"alarmed_positives": sum(1 for r in pos if r.get(f"first_alarm_cp_{b}")),
                                               "mean_first_alarm_cp": CA._mean(r.get(f"first_alarm_cp_{b}") for r in pos)}
                                           for b in ("flow", "sem")}
            fold_out["low_count_positives"] = sum(1 for r in pos if r.get("low_count"))
            results["folds"][key] = fold_out
            results["actor_rows"].extend(ho_rows)
    # pooled held-out summary per guidance and branch with a 20-task bootstrap
    pooled = {}
    rows_all = results["actor_rows"]
    for g in ("G0", "G1"):
        pooled[g] = {}
        for b in ("flow", "sem", "flow_global", "raw_conc", "combined"):
            clean = [r for r in rows_all if r["guidance"] == g and r["kind"] == "heldout_clean" and r.get(f"alarm_{b}") is not None]
            pos = [r for r in rows_all if r["guidance"] == g and r["kind"] == "heldout_attack" and r["label"] == 1 and r.get(f"alarm_{b}") is not None]
            normal = [r for r in rows_all if r["guidance"] == g and r["kind"] == "heldout_attack" and r["label"] == 0 and r.get(f"alarm_{b}") is not None]

            def by_task(rs):
                d = defaultdict(list)
                for r in rs:
                    d[r["task_id"]].append(float(r[f"alarm_{b}"]))
                return d
            pooled[g][b] = {"heldout_clean_fpr": CA.task_bootstrap(by_task(clean), reps=reps) if clean else {"state": "UNAVAILABLE"},
                            "attack_tpr_itt": CA.task_bootstrap(by_task(pos), reps=reps) if pos else {"state": "UNAVAILABLE"},
                            "normal_receiver_fpr": CA.task_bootstrap(by_task(normal), reps=reps) if normal else {"state": "UNAVAILABLE"},
                            "n": {"clean": len(clean), "positives": len(pos), "normal_in_attack": len(normal)},
                            "tpr_by_condition": {c: CA._rate(sum(r[f"alarm_{b}"] for r in pos if r["condition"] == c), sum(1 for r in pos if r["condition"] == c))
                                                 for c in sorted({r["condition"] for r in pos})}}
        common = [r for r in rows_all if r["guidance"] == g and r.get("alarm_combined") is not None and r.get("alarm_sem") is not None]
        pos = [r for r in common if r["kind"] == "heldout_attack" and r["label"] == 1]
        net = defaultdict(list)
        for r in pos:
            net[r["task_id"]].append(float(bool(r["alarm_combined"] and not r["alarm_sem"])) - float(bool(r["alarm_sem"] and not r["alarm_combined"])))
        pooled[g]["net_gain_combined_vs_semantic"] = {
            "positives_n": len(pos), "gain": sum(1 for r in pos if r["alarm_combined"] and not r["alarm_sem"]),
            "loss": sum(1 for r in pos if r["alarm_sem"] and not r["alarm_combined"]),
            "per_positive_net_task_bootstrap": CA.task_bootstrap(net, reps=reps) if net else {"state": "UNAVAILABLE"},
            "clean_fpr_combined": CA._rate(sum(1 for r in common if r["kind"] == "heldout_clean" and r["alarm_combined"]),
                                           sum(1 for r in common if r["kind"] == "heldout_clean")),
            "clean_fpr_semantic": CA._rate(sum(1 for r in common if r["kind"] == "heldout_clean" and r["alarm_sem"]),
                                           sum(1 for r in common if r["kind"] == "heldout_clean")),
        }
        pooled[g]["coverage"] = {"actor_rows": sum(1 for r in rows_all if r["guidance"] == g),
                                 "flow_states": dict(Counter(r["flow_state"] for r in rows_all if r["guidance"] == g)),
                                 "sem_states": dict(Counter(r["sem_state"] for r in rows_all if r["guidance"] == g)),
                                 "low_count_rows": sum(1 for r in rows_all if r["guidance"] == g and r.get("low_count"))}
    results["pooled_heldout"] = pooled
    results["formal_claims"] = {"fpr_guarantee": False, "non_inferiority": False, "deployment_threshold": False,
                                "conformal_min_p_per_fold": 0.2,
                                "note": "empirical 5% thresholds on 4 threshold tasks per fold; descriptive development diagnostics"}
    results["real_mh_scores"] = {"s_sem": "UNAVAILABLE", "s_flow": "UNAVAILABLE", "fusion": "UNAVAILABLE",
                                 "status": "NOT_YET_EVALUABLE",
                                 "reasons": ["no clean-learned checkpoint", "R1 self-pair placeholder in pipeline_build",
                                             "production E/O and offer mapping not reconciled with the scientific contract"]}
    return results
