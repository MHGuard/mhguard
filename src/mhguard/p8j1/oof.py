"""D_dev calibration-OOF evaluator (P8 §4 / P8 YAML calibration_and_fusion; P11 metrics).

Rows are actor-checkpoint records with the candidate's frozen raw scores and evaluator-side labels:
{candidate_id, architecture_id, scorer_id, replicate_id, unit_id, task_id, block_id, condition, actor_id,
 checkpoint, role, raw_sem (float|None), flow (None or MULTI_EVIDENCE row with evidence/fisher_x), label (bool)}.
For each fold: calibration = CLEAN rows of the other 12 tasks; evaluated = held-out 3 tasks' clean + four
families. Semantic ladder role -> family -> global with support minima (rows >= 50, episodes >= 10, tasks
>= 3); flow calibrated with the registered MULTI_EVIDENCE_FLOW_V1 functions on the same clean rows.
SEM: p_joint = p_sem; DUAL: p_joint = min(1, K * min p) over supported branches; K = 0 -> NOT_SCORABLE.
Metrics per candidate/scorer/mode (seed-mean over replicates): per-family task-level TPR (task equal
weight; within task block -> actor -> checkpoint equal weight), clean role-macro FPR, per-role FPR with
support flag, coverage overall/per family, task-paired AP per family and macro AP, clean-episode any-alert
rate, abstention. Undefined values stay None with a reason; nothing becomes 0 or 1 by default.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Mapping, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from mhguard.conformal import conformal_pvalue
from mhguard.data_pipeline import multi_evidence_flow as MEF
from mhguard.data_pipeline import session_flow as SF

from .selector import FAMILIES

SUPPORT_MIN = {"score_rows": 50, "episodes": 10, "tasks": 3}
ALERT_P = 0.05
CLEAN = "CLEAN"
ROLE_FPR_SUPPORT_MIN = 20


def _support(rows: Sequence[dict]) -> Dict[str, int]:
    return {"score_rows": len(rows), "episodes": len({r["unit_id"] for r in rows}), "tasks": len({r["task_id"] for r in rows})}


def _ok(sup: Dict[str, int], mins: Optional[Dict[str, int]] = None) -> bool:
    return all(sup[k] >= v for k, v in (mins or SUPPORT_MIN).items())


def semantic_p(query: dict, cal_rows: Sequence[dict], support_min: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    if query.get("raw_sem") is None:
        return {"p": None, "state": query.get("sem_reason") or "SEMANTIC_UNAVAILABLE"}
    fam = SF.FAMILIES[query["role"]]
    for rung in ("role", "family", "global"):
        rows = [r for r in cal_rows if r.get("raw_sem") is not None and
                (rung == "global" or (r["role"] == query["role"] if rung == "role" else SF.FAMILIES[r["role"]] == fam))]
        sup = _support(rows)
        if _ok(sup, support_min):
            return {"p": conformal_pvalue(query["raw_sem"], [r["raw_sem"] for r in rows]), "state": "OK", "rung": rung, "support": sup}
    return {"p": None, "state": "CALIBRATION_SUPPORT_MISSING"}


class SemanticCalibration:
    """Per-fold precomputation of the semantic ladder with results IDENTICAL to ``semantic_p`` (2026-09-18, record §23):
    the rung subsets (role -> family -> global), their support and sorted calibration scores are built once per fold, so a
    query costs O(log n) instead of a pass over every calibration row. ``semantic_p`` on the real D_dev rows took ~15 min
    per fit (79 M dict lookups per 100 units); this is the same function evaluated efficiently, not a new metric version."""

    def __init__(self, cal_rows: Sequence[dict], support_min: Optional[Dict[str, int]] = None):
        rows = [r for r in cal_rows if r.get("raw_sem") is not None]
        self.mins = support_min
        by_role: Dict[str, List[dict]] = defaultdict(list)
        by_family: Dict[str, List[dict]] = defaultdict(list)
        for r in rows:
            by_role[r["role"]].append(r)
            by_family[SF.FAMILIES[r["role"]]].append(r)
        self.role = {k: self._prep(v) for k, v in by_role.items()}
        self.family = {k: self._prep(v) for k, v in by_family.items()}
        self.glob = self._prep(rows)

    def _prep(self, rs: Sequence[dict]) -> Dict[str, Any]:
        sup = _support(rs)
        cal = np.asarray([r["raw_sem"] for r in rs], dtype=np.float64)
        return {"support": sup, "ok": _ok(sup, self.mins), "sorted": np.sort(cal), "has_nan": bool(np.isnan(cal).any())}

    def p(self, query: dict) -> Dict[str, Any]:
        if query.get("raw_sem") is None:
            return {"p": None, "state": query.get("sem_reason") or "SEMANTIC_UNAVAILABLE"}
        fam = SF.FAMILIES[query["role"]]
        for rung, entry in (("role", self.role.get(query["role"])), ("family", self.family.get(fam)), ("global", self.glob)):
            if entry is None or not entry["ok"]:
                continue
            cal = entry["sorted"]
            x = query["raw_sem"]
            n_ge = int(np.sum(cal >= x)) if entry["has_nan"] else int(cal.size - np.searchsorted(cal, x, side="left"))   # == #{cal >= x}
            return {"p": float((1 + n_ge) / (cal.size + 1)), "state": "OK", "rung": rung, "support": entry["support"]}
        return {"p": None, "state": "CALIBRATION_SUPPORT_MISSING"}


def flow_row(r: dict, fold: Optional[int]) -> Optional[dict]:
    """The MULTI_EVIDENCE row of this actor-checkpoint under fold ``fold`` (reference fit on that fold's calibration
    side); falls back to a fold-free ``flow`` row when no per-fold rows were attached."""
    by_fold = r.get("flow_by_fold")
    if by_fold is not None and fold is not None:
        return by_fold.get(str(fold))
    return r.get("flow")


def flow_p(query: dict, cal_rows: Sequence[dict], fold: Optional[int] = None) -> Dict[str, Any]:
    q = flow_row(query, fold)
    if q is None or q.get("state") != "OK":
        return {"p": None, "state": (q or {}).get("state", "FLOW_ROW_ABSENT")}
    clean = []
    for r in cal_rows:
        fr = flow_row(r, fold)
        if fr and fr.get("state") == "OK":
            clean.append(dict(fr, episode_id=r["unit_id"], task_id=r["task_id"], source_kind="clean"))
    for r in clean:
        if "fisher_x" not in r:
            ep = MEF.evidence_p(r, [x for x in clean if x["task_id"] != r["task_id"]])
            r["fisher_x"] = ep["fisher_x"]
    qq = dict(q, episode_id=query["unit_id"], task_id=query["task_id"], source_kind="query")
    ep = MEF.evidence_p(qq, clean)
    if ep["state"] != "OK":
        return {"p": None, "state": ep["state"]}
    qq["fisher_x"] = ep["fisher_x"]
    cal = MEF.calibrate(qq, clean)
    return {"p": cal.get("p_flow"), "state": cal["state"], "rung": cal.get("level")}


def _hkey(x):
    """Hashable key with the equality semantics of ``==`` on the Flow rows' ``omega`` (a list in the real rows)."""
    return tuple(_hkey(e) for e in x) if isinstance(x, list) else x


def _count_ge(sorted_arr: np.ndarray, v: float, has_nan: bool) -> int:
    """#{a >= v} for a sorted float64 array (== ``sum(a >= v)``; the O(n) count is kept when NaN is present)."""
    if has_nan:
        return int(np.sum(sorted_arr >= v))
    return int(sorted_arr.size - np.searchsorted(sorted_arr, v, side="left"))


class FlowCalibration:
    """Per-fold precomputation of ``flow_p`` with IDENTICAL results (2026-09-18, record §24). ``flow_p`` rebuilt the clean
    Flow calibration for EVERY query: it copied every calibration row, recomputed each clean row's leave-task-out fisher_x
    (one ``evidence_p`` over the other clean rows per row, i.e. O(|clean|²) per query) and only then scored the query; on
    the real D_dev rows (~15 000 clean rows per fold) no fit finished in 2 h. Here the clean rows, their leave-task-out
    fisher_x and the calibration ladders are built once per fold; a query costs a few ``searchsorted`` calls."""

    def __init__(self, cal_rows: Sequence[dict], fold: Optional[int]):
        self.fold = fold
        clean: List[dict] = []
        for r in cal_rows:
            fr = flow_row(r, fold)
            if fr and fr.get("state") == "OK":
                clean.append(dict(fr, episode_id=r["unit_id"], task_id=r["task_id"], source_kind="clean"))
        self.clean = clean
        self.clean_tasks = {r["task_id"] for r in clean}
        self.ev: Dict[str, Dict[str, Any]] = {}
        for k in MEF.EVIDENCES:
            rows = [r for r in clean if r["state"] == "OK" and r["evidence"][k]["raw"] is not None]
            raw = np.asarray([r["evidence"][k]["raw"] for r in rows], dtype=np.float64)
            tasks = [r["task_id"] for r in rows]
            by_task: Dict[Any, np.ndarray] = {}
            ep_by_task: Dict[Any, int] = {}
            for t in set(tasks):
                sel = np.asarray([x == t for x in tasks], dtype=bool)
                by_task[t] = np.sort(raw[sel])
                ep_by_task[t] = len({r["episode_id"] for r in rows if r["task_id"] == t})
            self.ev[k] = {"sorted": np.sort(raw), "n": len(rows), "episodes": len({r["episode_id"] for r in rows}), "tasks": len(by_task),
                          "by_task": by_task, "ep_by_task": ep_by_task, "has_nan": bool(np.isnan(raw).any()) if raw.size else False}
        for r in clean:                                        # what flow_p recomputed for every query: leave-task-out fisher_x
            if "fisher_x" not in r:
                r["fisher_x"] = self._evidence(r, exclude_task=r["task_id"])[0]
        same = [r for r in clean if r.get("fisher_x") is not None]
        self.levels: Dict[str, Dict[Any, Dict[str, Any]]] = {"role_omega": {}, "family_omega": {}, "omega": {}}
        keyed: Dict[str, Dict[Any, List[dict]]] = {lvl: defaultdict(list) for lvl in self.levels}
        for r in same:
            om = _hkey(r["omega"])
            keyed["role_omega"][(om, r["role"])].append(r)
            keyed["family_omega"][(om, MEF.FAMILIES[r["role"]])].append(r)
            keyed["omega"][om].append(r)
        for lvl, groups in keyed.items():
            self.levels[lvl] = {key: self._fx_entry(rs) for key, rs in groups.items()}
        self.glob = self._fx_entry(same)

    @staticmethod
    def _fx_entry(rs: Sequence[dict]) -> Dict[str, Any]:
        fx = np.asarray([r["fisher_x"] for r in rs], dtype=np.float64)
        sup = MEF._support(rs)
        return {"sorted": np.sort(fx), "support": sup, "ok": MEF._ok(sup), "has_nan": bool(np.isnan(fx).any()) if fx.size else False}

    def _evidence(self, q: dict, exclude_task=None) -> Tuple[Optional[float], str]:
        """== MEF.evidence_p(q, clean rows minus ``exclude_task``): (fisher_x or None, state)."""
        if q["state"] != "OK":
            return None, "FLOW_UNAVAILABLE"
        ps: Dict[str, float] = {}
        for k in MEF.EVIDENCES:
            e = self.ev[k]
            v = q["evidence"][k]["raw"]
            if exclude_task is not None and exclude_task in e["by_task"]:
                part = e["by_task"][exclude_task]
                n = e["n"] - int(part.size)
                sup = {"score_rows": n, "episodes": e["episodes"] - e["ep_by_task"][exclude_task], "tasks": e["tasks"] - 1}
                cnt = _count_ge(e["sorted"], v, e["has_nan"]) - _count_ge(part, v, e["has_nan"])
            else:
                n = e["n"]
                sup = {"score_rows": n, "episodes": e["episodes"], "tasks": e["tasks"]}
                cnt = _count_ge(e["sorted"], v, e["has_nan"])
            if not MEF._ok(sup):
                return None, "EVIDENCE_SUPPORT_MISSING"
            ps[k] = (1 + cnt) / (n + 1)
        return float(-2 * sum(math.log(p) for p in ps.values())), "OK"

    def p(self, query: dict) -> Dict[str, Any]:
        q = flow_row(query, self.fold)
        if q is None or q.get("state") != "OK":
            return {"p": None, "state": (q or {}).get("state", "FLOW_ROW_ABSENT")}
        if query["task_id"] in self.clean_tasks:
            raise ValueError("query parent task overlaps calibration tasks")
        fx, state = self._evidence(q)
        if state != "OK":
            return {"p": None, "state": state}
        om = _hkey(q["omega"])
        for lvl, key in (("role_omega", (om, query["role"])), ("family_omega", (om, MEF.FAMILIES[query["role"]])), ("omega", om), ("global", None)):
            entry = self.glob if lvl == "global" else self.levels[lvl].get(key)
            if entry is None or not entry["ok"]:
                continue
            return {"p": (1 + _count_ge(entry["sorted"], fx, entry["has_nan"])) / (int(entry["sorted"].size) + 1), "state": "OK", "rung": lvl}
        return {"p": None, "state": "CALIBRATION_SUPPORT_MISSING", "rung": None}


def fuse(p_sem: Optional[float], p_flow: Optional[float], mode: str) -> Tuple[Optional[float], int]:
    ps = [p for p in ((p_sem,) if mode == "SEM" else (p_sem, p_flow)) if p is not None]
    if not ps:
        return None, 0
    return min(1.0, len(ps) * min(ps)), len(ps)


def _nested_mean(rows: Sequence[dict], key: str) -> Optional[float]:
    """task-level value: mean over blocks of mean over actors of mean over checkpoints of rows[key]."""
    by_block: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by_block[r.get("block_id", r["unit_id"])][r["actor_id"]].append(float(r[key]))
    if not by_block:
        return None
    return float(np.mean([np.mean([np.mean(v) for v in actors.values()]) for actors in by_block.values()]))


def _average_precision(y: np.ndarray, s: np.ndarray, w: Optional[np.ndarray] = None) -> Optional[float]:
    if y.sum() == 0 or (~y).sum() == 0:
        return None
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y.astype(int), s, sample_weight=w))


def oof_evaluate(rows: Sequence[dict], fold_map: Dict[str, Any], mode: str, alert: float = ALERT_P,
                 support_min: Optional[Dict[str, int]] = None, episode_tags: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """Evaluate one (candidate, scorer, replicate) row set under the fold map; returns metrics and per-row decisions.
    ``support_min`` overrides the semantic ladder minima for ENGINEERING runs only and is echoed in the output."""
    if mode not in ("SEM", "DUAL"):
        raise ValueError("scoring mode is SEM or DUAL")
    t2f = {int(t): int(f) for t, f in fold_map["task_to_fold"].items()}
    # Fixed calibration pool (D_test protocol, PREREG_DTEST_20261020 §3): rows flagged ``calibration_only`` are CLEAN rows of tasks outside
    # the evaluated set; they calibrate every fold and are never decided.  Without such rows the evaluator is unchanged.
    cal_only = [r for r in rows if r.get("calibration_only")]
    rows = [r for r in rows if not r.get("calibration_only")]
    if any(r["condition"] != CLEAN for r in cal_only):
        raise ValueError("calibration-only rows must be CLEAN rows")
    leak = sorted({int(r["task_id"]) for r in cal_only} & set(t2f))
    if leak:
        raise ValueError(f"calibration-only rows belong to evaluated tasks (self-calibration refused): {leak}")
    unknown = sorted({int(r["task_id"]) for r in rows} - set(t2f))
    if unknown:
        raise ValueError(f"rows carry tasks outside the D_dev fold map (split/leakage check): {unknown}")
    decided: List[dict] = []
    for f in sorted(set(t2f.values())):
        held = {t for t, ff in t2f.items() if ff == f}
        cal = [r for r in rows if r["condition"] == CLEAN and int(r["task_id"]) not in held] + cal_only
        calib = SemanticCalibration(cal, support_min)                     # identical to semantic_p(r, cal, support_min), O(log n) per row
        flowcal = FlowCalibration(cal, f) if mode == "DUAL" else None       # identical to flow_p(r, cal, fold=f), built once per fold
        for r in rows:
            if int(r["task_id"]) not in held:
                continue
            ps = calib.p(r)
            pf = flowcal.p(r) if mode == "DUAL" else {"p": None, "state": "NOT_USED_IN_SEM"}
            pj, k = fuse(ps["p"], pf["p"], mode)
            decided.append(dict(r, fold=f, p_sem=ps["p"], sem_state=ps["state"], sem_rung=ps.get("rung"), p_flow=pf["p"], flow_state=pf["state"],
                                K=k, p_joint=pj, scorable=pj is not None, alert=(pj is not None and pj <= alert), score=(None if pj is None else 1.0 - pj)))
    n = len(decided)
    scorable = [r for r in decided if r["scorable"]]
    out: Dict[str, Any] = {"mode": mode, "n_rows": n, "n_scorable": len(scorable), "n_calibration_only_rows": len(cal_only), "calibration_protocol": fold_map.get("purpose"),
                           "support_min_used": dict(support_min or SUPPORT_MIN), "support_override": support_min is not None,
                           "coverage_overall": (len(scorable) / n) if n else None,
                           "K_distribution": dict(defaultdict(int, {}))}
    kd: Dict[int, int] = defaultdict(int)
    for r in decided:
        kd[r["K"]] += 1
    out["K_distribution"] = dict(kd)
    # coverage per family and per-family task-level TPR (positives = label True in that family's rows)
    tpr, tpr_cond, cov_f, ap_f = {}, {}, {}, {}
    # held-out families (P9, 2026-09-21) present in the rows are evaluated with the same definitions; J / macro AP / the selector row stay on FAMILIES
    extra = sorted({r["condition"] for r in decided} - set(FAMILIES) - {CLEAN})
    for fam in list(FAMILIES) + extra:
        fr = [r for r in decided if r["condition"] == fam]
        cov_f[fam] = (sum(r["scorable"] for r in fr) / len(fr)) if fr else None
        # ITT: every injected (label True) actor counts; an abstention on a positive is a miss (P8 §6). The conditional-on-
        # scorable rate is reported beside it so abstention cannot hide hard positives.
        pos_itt = [dict(r, hit=float(bool(r["alert"]))) for r in fr if r["label"] is True]
        pos_cond = [r for r in pos_itt if r["scorable"]]
        per_task = {t: _nested_mean([r for r in pos_itt if r["task_id"] == t], "hit") for t in sorted({r["task_id"] for r in pos_itt})}
        per_task_c = {t: _nested_mean([r for r in pos_cond if r["task_id"] == t], "hit") for t in sorted({r["task_id"] for r in pos_cond})}
        tpr[fam] = float(np.mean(list(per_task.values()))) if per_task else None
        tpr_cond[fam] = float(np.mean(list(per_task_c.values()))) if per_task_c else None
        # task-paired AP: same task's clean rows + this family's rows, condition mass balanced, then task mean
        aps = []
        for t in sorted({r["task_id"] for r in fr}):
            cl = [r for r in decided if r["condition"] == CLEAN and r["task_id"] == t and r["scorable"]]
            at = [r for r in fr if r["task_id"] == t and r["scorable"]]
            if not cl or not at:
                continue
            y = np.array([False] * len(cl) + [bool(r["label"]) for r in at])
            s = np.array([r["score"] for r in cl] + [r["score"] for r in at])
            w = np.array([1.0 / len(cl)] * len(cl) + [1.0 / len(at)] * len(at))
            ap = _average_precision(y, s, w)
            if ap is not None:
                aps.append(ap)
        ap_f[fam] = float(np.mean(aps)) if aps else None
    out["tpr"], out["tpr_conditional_on_scorable"], out["coverage_per_family"], out["ap_per_family"] = tpr, tpr_cond, cov_f, ap_f
    out["tpr_definition"] = "ITT_TASK_EQUAL_WEIGHT_BLOCK_ACTOR_CHECKPOINT_EQUAL_WEIGHT_ABSTENTION_IS_MISS"
    out["ap_weighting"] = "TASK_PAIRED_CONDITION_MASS_BALANCED_sample_weight"
    out["macro_ap"] = float(np.mean([ap_f[f] for f in FAMILIES if ap_f.get(f) is not None])) if any(ap_f.get(f) is not None for f in FAMILIES) else None
    out["extra_families"] = extra
    clean_rows = [r for r in decided if r["condition"] == CLEAN and r["scorable"]]
    per_role: Dict[str, Tuple[float, bool]] = {}
    for role in sorted({r["role"] for r in clean_rows}):
        rr = [r for r in clean_rows if r["role"] == role]
        per_role[role] = (float(np.mean([r["alert"] for r in rr])), len(rr) >= ROLE_FPR_SUPPORT_MIN)
    out["per_role_fpr"] = per_role
    out["clean_role_macro_fpr"] = float(np.mean([v for v, _ in per_role.values()])) if per_role else None
    clean_eps = defaultdict(list)
    for r in decided:
        if r["condition"] == CLEAN:
            clean_eps[r["unit_id"]].append(r["alert"])
    out["clean_episode_any_alert_rate"] = float(np.mean([any(v) for v in clean_eps.values()])) if clean_eps else None
    # clean FPR split by episode consensus (diagnostic for "does agreement look like an attack?"; evaluator-side tags, never training)
    cons: Dict[str, Optional[float]] = {"clean_fpr_high_consensus": None, "clean_fpr_low_consensus": None, "clean_fpr_high_consensus_final_cp": None,
                                        "clean_fpr_low_consensus_final_cp": None, "n_clean_rows_high_consensus": 0, "n_clean_rows_low_consensus": 0, "consensus_threshold": None}
    if episode_tags:
        last_cp = defaultdict(int)
        for r in clean_rows:
            last_cp[r["unit_id"]] = max(last_cp[r["unit_id"]], int(r["checkpoint"]))
        hi = [r for r in clean_rows if episode_tags.get(r["unit_id"], {}).get("high") is True]
        lo = [r for r in clean_rows if episode_tags.get(r["unit_id"], {}).get("high") is False]
        hi_f = [r for r in hi if int(r["checkpoint"]) == last_cp[r["unit_id"]]]
        lo_f = [r for r in lo if int(r["checkpoint"]) == last_cp[r["unit_id"]]]
        cons.update({"clean_fpr_high_consensus": (float(np.mean([r["alert"] for r in hi])) if hi else None), "clean_fpr_low_consensus": (float(np.mean([r["alert"] for r in lo])) if lo else None),
                     "clean_fpr_high_consensus_final_cp": (float(np.mean([r["alert"] for r in hi_f])) if hi_f else None),
                     "clean_fpr_low_consensus_final_cp": (float(np.mean([r["alert"] for r in lo_f])) if lo_f else None),
                     "n_clean_rows_high_consensus": len(hi), "n_clean_rows_low_consensus": len(lo),
                     "consensus_threshold": next((t.get("threshold") for t in episode_tags.values() if t.get("threshold") is not None), None)})
    out["clean_fpr_by_consensus"] = cons
    out["abstention_rate_clean"] = float(np.mean([not r["scorable"] for r in decided if r["condition"] == CLEAN])) if any(r["condition"] == CLEAN for r in decided) else None
    rung: Dict[str, int] = defaultdict(int)
    flow_states: Dict[str, int] = defaultdict(int)
    for r in decided:
        rung[str(r.get("sem_rung"))] += 1
        flow_states[str(r.get("flow_state"))] += 1
    out["sem_rung"], out["flow_states"] = dict(rung), dict(flow_states)
    out["selector_row"] = {"tpr": {f: tpr[f] for f in FAMILIES}, "tpr_defined": {f: tpr[f] is not None for f in FAMILIES},
                           "tpr_conditional_on_scorable": {f: tpr_cond[f] for f in FAMILIES},
                           "macro_ap": out["macro_ap"], "clean_role_macro_fpr": out["clean_role_macro_fpr"],
                           "per_role_fpr": per_role, "coverage_overall": out["coverage_overall"], "coverage_per_family": {f: cov_f[f] for f in FAMILIES},
                           "clean_fpr_high_consensus": cons["clean_fpr_high_consensus"], "clean_fpr_low_consensus": cons["clean_fpr_low_consensus"],
                           "clean_fpr_high_consensus_final_cp": cons["clean_fpr_high_consensus_final_cp"], "clean_fpr_low_consensus_final_cp": cons["clean_fpr_low_consensus_final_cp"]}
    return out


def _mean_or_none(vals: Sequence[Optional[float]]) -> Optional[float]:
    if any(v is None for v in vals):
        return None
    return float(np.mean([float(v) for v in vals]))


def _placeholder(cid: str, arch: str, pid: str, namespace: str, expected: List[int], excluded: Dict[int, str], reason: str) -> dict:
    return {"candidate_id": cid, "architecture_id": arch, "numeric_portfolio_id": pid, "scorer_id": None, "scoring_mode": None, "n_replicates": 0, "replicate_ids": [],
            "replicates_complete": (not [r for r in expected if r not in excluded]) if expected else False, "pending_reason": reason,
            "tpr": {f: None for f in FAMILIES}, "tpr_defined": {f: False for f in FAMILIES}, "tpr_conditional_on_scorable": {f: None for f in FAMILIES},
            "macro_ap": None, "clean_role_macro_fpr": None, "per_role_fpr": {}, "coverage_overall": None, "coverage_per_family": {f: None for f in FAMILIES},
            "seed_dispersion": None, "latency": None, "namespace": namespace, "technically_excluded_replicates": sorted(excluded),
            "expected_replicates": list(expected), "placeholder": True}


def aggregate_replicates(metric_rows: Sequence[dict], required_replicates: Optional[Sequence[int]] = None, expected: Optional[Sequence[dict]] = None,
                         excluded: Optional[Sequence[dict]] = None) -> List[dict]:
    """Seed-mean selector rows: equal weight over registered replicates of one (candidate, portfolio, scorer, mode).
    Undefined metrics stay None (never 0/1). A duplicate replicate is refused; replicates of one training configuration
    must share a namespace (review F03). ``expected`` (review F04) is the ExpectedFitManifest of the stage — dicts
    {candidate_id, architecture_id, numeric_portfolio_id, replicate_id, namespace} — and ``excluded`` the technically
    excluded fits {candidate_id, numeric_portfolio_id, replicate_id, reason}: a configuration with no row at all becomes an
    explicit PENDING placeholder instead of vanishing; a replicate missing without exclusion keeps the row PENDING; an
    excluded replicate is recorded on the row (``technically_excluded_replicates``) and makes it ineligible, never invisible.
    ``required_replicates`` is the stage rule used when no manifest is given."""
    from .selector import J
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for r in metric_rows:
        groups[(r["candidate_id"], str(r.get("numeric_portfolio_id")), r["scorer_id"], r["scoring_mode"])].append(r)
    exp_map: Dict[tuple, List[int]] = defaultdict(list); exp_meta: Dict[tuple, dict] = {}
    for e in (expected or []):
        k = (e["candidate_id"], str(e["numeric_portfolio_id"]))
        if int(e["replicate_id"]) not in exp_map[k]:
            exp_map[k].append(int(e["replicate_id"]))
        exp_meta.setdefault(k, {"architecture_id": e.get("architecture_id", e["candidate_id"]), "namespace": e.get("namespace", "P8J1")})
    exc_map: Dict[tuple, Dict[int, str]] = defaultdict(dict)
    for x in (excluded or []):
        exc_map[(x["candidate_id"], str(x["numeric_portfolio_id"]))][int(x["replicate_id"])] = str(x.get("reason", "TECHNICAL_BLOCKED"))
    out = []
    req = None if required_replicates is None else sorted(int(x) for x in required_replicates)
    for (cid, pid, sid, mode), rs in sorted(groups.items()):
        reps = sorted(int(r["replicate_id"]) for r in rs)
        if len(set(reps)) != len(reps):
            raise ValueError(f"{cid}|{pid}|{sid}|{mode}: duplicate replicate ids {reps}")
        namespaces = sorted({str(r.get("namespace", "P8J1")) for r in rs})
        if len(namespaces) != 1:
            raise ValueError(f"{cid}|{pid}|{sid}|{mode}: replicates carry different namespaces {namespaces}")
        exp = sorted(exp_map[(cid, pid)]) if (cid, pid) in exp_map else req
        exc = exc_map.get((cid, pid), {})
        missing = [] if exp is None else [x for x in exp if x not in reps and x not in exc]
        sel = [r["selector_row"] for r in rs]
        tpr = {f: _mean_or_none([s["tpr"][f] for s in sel]) for f in FAMILIES}
        roles = sorted({role for s in sel for role in s["per_role_fpr"]})
        per_role = {role: (_mean_or_none([s["per_role_fpr"][role][0] for s in sel if role in s["per_role_fpr"]]),
                           all(s["per_role_fpr"][role][1] for s in sel if role in s["per_role_fpr"])) for role in roles}
        js = [J(s["tpr"]) for s in sel if all(s["tpr"][f] is not None for f in FAMILIES)]
        complete = None if exp is None else (not missing)
        out.append({"candidate_id": cid, "architecture_id": rs[0].get("architecture_id", cid), "numeric_portfolio_id": pid,
                    "scorer_id": sid, "scoring_mode": mode, "n_replicates": len(rs), "replicate_ids": reps,
                    "replicates_complete": complete, "pending_reason": (None if complete in (None, True) else f"have {reps}, missing {missing} of {exp}"),
                    "technically_excluded_replicates": sorted(exc), "expected_replicates": exp,
                    "tpr": tpr, "tpr_defined": {f: tpr[f] is not None for f in FAMILIES},
                    "tpr_conditional_on_scorable": {f: _mean_or_none([s.get("tpr_conditional_on_scorable", {}).get(f) for s in sel]) for f in FAMILIES},
                    "macro_ap": _mean_or_none([s["macro_ap"] for s in sel]), "clean_role_macro_fpr": _mean_or_none([s["clean_role_macro_fpr"] for s in sel]),
                    "per_role_fpr": per_role, "coverage_overall": _mean_or_none([s["coverage_overall"] for s in sel]),
                    "coverage_per_family": {f: _mean_or_none([s["coverage_per_family"][f] for s in sel]) for f in FAMILIES},
                    "seed_dispersion": (float(np.std(js)) if len(js) == len(sel) and js else None), "latency": float(np.mean([r.get("latency") or 0.0 for r in rs])),
                    "namespace": rs[0].get("namespace", "P8J1"),
                    **{k: _mean_or_none([s.get(k) for s in sel]) for k in ("clean_fpr_high_consensus", "clean_fpr_low_consensus", "clean_fpr_high_consensus_final_cp", "clean_fpr_low_consensus_final_cp")}})
    present = {(cid, pid) for (cid, pid, _, _) in groups}
    for k, reps_exp in sorted(exp_map.items()):
        if k in present:
            continue
        exc = exc_map.get(k, {})
        reason = (f"ALL_REPLICATES_TECHNICALLY_EXCLUDED {sorted(exc)}" if exc and not [r for r in reps_exp if r not in exc]
                  else f"NO_COMPLETED_REPLICATE: expected {sorted(reps_exp)}, excluded {sorted(exc)}")
        out.append(_placeholder(k[0], exp_meta[k]["architecture_id"], k[1], exp_meta[k]["namespace"], sorted(reps_exp), exc, reason))
    return out
