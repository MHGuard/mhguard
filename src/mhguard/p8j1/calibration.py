"""P8.6 final calibration on D_calibration (opened once, after the model/scorer/mode freeze) and the deployment rule.

HIERARCHICAL_EMPIRICAL_CLEAN_CALIBRATION: the frozen candidate scores every scorable actor-checkpoint of the D_calibration
CLEAN episodes with the selected scorer against the D_fit reference bank; those raw scores form the calibration bank,
laddered role -> family -> global under the registered support minima (rows >= 50, episodes >= 10, tasks >= 3).
Deployment p_sem = (1 + #{bank >= raw}) / (n + 1) at the first supported rung. The Flow branch keeps its own reference
(fit on D_fit clean public episodes) and a clean fisher_x bank from D_calibration; p_joint = min(1, K * min p).
Nothing here re-selects a model: insufficient support and the realised clean alert rate are reported as they are.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from mhguard.conformal import conformal_pvalue
from mhguard.data_pipeline import multi_evidence_flow as MEF
from mhguard.data_pipeline import session_flow as SF
from mhguard.view_v2.scoring import flow_public_episode
from mhguard.view_v2.view_builder import AgentRoundGraphViewV2

from .ddev import encode_views
from .oof import ALERT_P, SUPPORT_MIN, fuse
from .package import ROLE_INDEX_ORDER
from .scorers import NormalScorer

POLICY = "HIERARCHICAL_EMPIRICAL_CLEAN_CALIBRATION"


def _support(rows: Sequence[dict], mins: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    sup = {"score_rows": len(rows), "episodes": len({r["unit_id"] for r in rows}), "tasks": len({r["task_id"] for r in rows})}
    sup["supported"] = all(sup[k] >= v for k, v in (mins or SUPPORT_MIN).items())
    return sup


def semantic_calibration(model: torch.nn.Module, relation: str, scorer: NormalScorer, dcal_views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]],
                         task_of_unit: Mapping[str, int], device: str, support_min: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    rows: List[dict] = []
    for u in sorted(dcal_views_by_unit):
        for enc in encode_views(model, relation, dcal_views_by_unit[u], device):
            for i, a in enumerate(enc["view"].actor_ids):
                if not enc["scorable"][i]:
                    continue
                raw, why = scorer.score(enc["z"][i], enc["roles"][i])
                if raw is None:
                    continue
                rows.append({"unit_id": u, "task_id": int(task_of_unit[u]), "checkpoint": int(enc["view"].checkpoint_index), "actor_id": a,
                             "role": enc["roles"][i], "raw_sem": float(raw)})
    return bank_from_rows(rows, scorer_id=scorer.scorer_id, relation=relation, unit_ids=sorted(dcal_views_by_unit),
                          tasks=sorted({int(task_of_unit[u]) for u in dcal_views_by_unit}), support_min=support_min)


def bank_from_rows(rows: Sequence[dict], *, scorer_id: str, relation: str, unit_ids: Sequence[str], tasks: Sequence[int],
                   support_min: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    """Calibration bank from raw-score rows {unit_id, task_id, checkpoint, actor_id, role, raw_sem}. ``support_min`` below the
    registered minima is an ENGINEERING override, recorded in the manifest and honoured by the deployment ladder."""
    rows = list(rows)
    mins = dict(support_min or SUPPORT_MIN)
    by_role = {r: _support([x for x in rows if x["role"] == r], mins) for r in ROLE_INDEX_ORDER}
    fams = sorted(set(SF.FAMILIES.values()))
    by_family = {f: _support([x for x in rows if SF.FAMILIES[x["role"]] == f], mins) for f in fams}
    arrays = {"raw_sem": np.array([r["raw_sem"] for r in rows], dtype=np.float32),
              "role_index": np.array([ROLE_INDEX_ORDER.index(r["role"]) for r in rows], dtype=np.int64),
              "task_id": np.array([r["task_id"] for r in rows], dtype=np.int64), "checkpoint": np.array([r["checkpoint"] for r in rows], dtype=np.int64)}
    manifest = {"policy": POLICY, "alpha": ALERT_P, "scorer_id": scorer_id, "relation": relation, "rows": len(rows), "role_index_order": list(ROLE_INDEX_ORDER),
                "support_min": mins, "support_override": support_min is not None, "by_role": by_role, "by_family": by_family, "global": _support(rows, mins),
                "unit_ids": list(unit_ids), "tasks": list(tasks),
                "role_family_map": dict(SF.FAMILIES), "p_rule": "(1 + #{bank >= raw}) / (n + 1) at first supported rung role->family->global"}
    return {"arrays": arrays, "manifest": manifest, "rows": rows}


def deployment_p_sem(raw: Optional[float], role: str, cal: Dict[str, Any]) -> Dict[str, Any]:
    if raw is None:
        return {"p": None, "state": "SEMANTIC_UNAVAILABLE"}
    bank, ridx = np.asarray(cal["arrays"]["raw_sem"], dtype=float), np.asarray(cal["arrays"]["role_index"])
    order = cal["manifest"]["role_index_order"]
    fam_of = cal["manifest"]["role_family_map"]
    for rung in ("role", "family", "global"):
        if rung == "role":
            sel = ridx == order.index(role)
            sup = cal["manifest"]["by_role"][role]
        elif rung == "family":
            sel = np.array([fam_of[order[i]] == fam_of[role] for i in ridx], dtype=bool) if len(ridx) else np.zeros(0, dtype=bool)
            sup = cal["manifest"]["by_family"][fam_of[role]]
        else:
            sel = np.ones(len(bank), dtype=bool)
            sup = cal["manifest"]["global"]
        if sup["supported"]:
            return {"p": conformal_pvalue(float(raw), bank[sel].tolist()), "rung": rung, "state": "OK", "n": int(sel.sum())}
    return {"p": None, "state": "CALIBRATION_SUPPORT_MISSING"}


def flow_reference(fit_clean_views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], task_of_unit: Mapping[str, int]) -> Dict[str, Any]:
    public = {u: flow_public_episode(vs) for u, vs in fit_clean_views_by_unit.items()}
    obs = {u: MEF.observations(pe) for u, pe in public.items()}
    ref = MEF.fit_reference([{"episode_id": u, "source_kind": "clean", "task_id": int(task_of_unit[u]), "observations": obs[u]} for u in sorted(public)])
    return {"arrays": {"choice_beta": np.asarray(ref["choice_model"]["beta"], dtype=np.float32)},
            "manifest": {"score_id": MEF.SCORE_ID, "reference": ref, "reference_digest": MEF.reference_digest(ref), "n_episodes": len(public),
                         "n_tasks": len({int(task_of_unit[u]) for u in public})}}


def flow_calibration(reference: Dict[str, Any], dcal_clean_views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]],
                     task_of_unit: Mapping[str, int]) -> Dict[str, Any]:
    """Clean D_calibration rows scored against the D_fit reference; fisher_x of each row from the other D_cal tasks."""
    ref = reference["manifest"]["reference"]
    rows: List[dict] = []
    for u in sorted(dcal_clean_views_by_unit):
        obs = MEF.observations(flow_public_episode(dcal_clean_views_by_unit[u]))
        rows += MEF.stamp(MEF.score(obs, ref), episode_id=u, task_id=int(task_of_unit[u]), source_kind="clean")
    for r in rows:
        ep = MEF.evidence_p(r, [x for x in rows if x["task_id"] != r["task_id"]])
        r["fisher_x"] = ep["fisher_x"]
        r["evidence_state"] = ep["state"]
    states = {}
    for r in rows:
        states[r["evidence_state"]] = states.get(r["evidence_state"], 0) + 1
    return {"rows": rows, "n_rows": len(rows), "n_with_fisher_x": sum(r["fisher_x"] is not None for r in rows), "evidence_states": states,
            "reference_digest": reference["manifest"]["reference_digest"]}


def deployment_p_flow(query_row: Optional[dict], flow_cal: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if flow_cal is None:
        return {"p": None, "state": "TYPED_DISABLED_COMPONENT_SEM_SELECTED"}
    if query_row is None or query_row.get("state") != "OK":
        return {"p": None, "state": (query_row or {}).get("state", "FLOW_ROW_ABSENT")}
    clean = [r for r in flow_cal["rows"] if r.get("fisher_x") is not None]
    ep = MEF.evidence_p(query_row, clean)
    if ep["state"] != "OK":
        return {"p": None, "state": ep["state"]}
    q = dict(query_row, fisher_x=ep["fisher_x"])
    cal = MEF.calibrate(q, clean)
    return {"p": cal.get("p_flow"), "state": cal["state"], "rung": cal.get("level")}


def deployment_decision(raw_sem: Optional[float], role: str, sem_cal: Dict[str, Any], flow_query_row: Optional[dict], flow_cal: Optional[Dict[str, Any]],
                        mode: str, alpha: float = ALERT_P) -> Dict[str, Any]:
    ps = deployment_p_sem(raw_sem, role, sem_cal)
    pf = deployment_p_flow(flow_query_row, flow_cal) if mode == "DUAL" else {"p": None, "state": "NOT_USED_IN_SEM"}
    pj, k = fuse(ps["p"], pf["p"], mode)
    return {"p_sem": ps, "p_flow": pf, "K": k, "p_joint": pj, "scorable": pj is not None, "alert": (pj is not None and pj <= alpha),
            "score": None if pj is None else 1.0 - pj}


def clean_alert_rate(sem_cal: Dict[str, Any], mode: str, flow_cal: Optional[Dict[str, Any]] = None, alpha: float = ALERT_P) -> Dict[str, Any]:
    """Realised in-bank clean alert rate under the deployment rule of the requested mode. SEM: semantic branch only. DUAL:
    the D_calibration row's own Flow row is joined by (unit, checkpoint, actor) and calibrated against the clean Flow bank of
    the OTHER tasks (the module refuses same-task calibration), then fused exactly as at deployment. The in-bank semantic
    p is optimistic (each row's bank contains itself); the honest rate is the OOF D_dev clean rate (review B4)."""
    if mode not in ("SEM", "DUAL"):
        raise ValueError("mode is SEM or DUAL")
    rows = sem_cal["rows"]
    flow_rows = {} if not flow_cal else {(r["episode_id"], int(r["cp"]), r["actor"]): r for r in flow_cal["rows"]}
    n_alert, n_scor, k_hist = 0, 0, {}
    for r in rows:
        fq, fbank = None, None
        if mode == "DUAL":
            if flow_cal is None:
                raise ValueError("DUAL clean alert rate needs the Flow calibration bank")
            fq = flow_rows.get((r["unit_id"], int(r["checkpoint"]), r["actor_id"]))
            fbank = {"rows": [x for x in flow_cal["rows"] if x["task_id"] != r["task_id"]]}
        d = deployment_decision(r["raw_sem"], r["role"], sem_cal, fq, fbank, mode)
        n_scor += int(d["scorable"])
        n_alert += int(d["alert"])
        k_hist[d["K"]] = k_hist.get(d["K"], 0) + 1
    return {"mode": mode, "n_rows": len(rows), "n_scorable": n_scor, "alert_rate_in_bank": (n_alert / n_scor) if n_scor else None, "alpha": alpha,
            "K_distribution": k_hist, "semantic_in_bank": True, "flow_calibration": "OTHER_TASKS_ONLY" if mode == "DUAL" else "NOT_USED",
            "note": "in-bank semantic p is optimistic; the honest clean rate is the OOF D_dev clean rate"}


def scoring_policy(*, scorer_id: str, mode: str, relation: str, alpha: float = ALERT_P) -> Dict[str, Any]:
    return {"schema": "mhguard-p8j1-scoring-policy-v1", "scorer_id": scorer_id, "scoring_mode": mode, "relation": relation, "alpha": alpha,
            "semantic": {"policy": POLICY, "ladder": ["role", "family", "global"], "support_min": dict(SUPPORT_MIN), "score_direction": "HIGHER_MORE_ANOMALOUS"},
            "flow": {"score_id": MEF.SCORE_ID, "used": mode == "DUAL", "ladder": ["role_omega", "family_omega", "omega", "global"]},
            "fusion": "p_joint = min(1, K * min_j p_j); score = 1 - p_joint; K = 0 -> NOT_SCORABLE", "abstention": "TYPED_NOT_SCORABLE_NEVER_ZERO"}


def calibration_digest(cal: Dict[str, Any]) -> str:
    h = hashlib.sha256()
    for k in sorted(cal["arrays"]):
        h.update(k.encode()); h.update(np.ascontiguousarray(cal["arrays"][k]).tobytes())
    h.update(json.dumps(cal["manifest"], sort_keys=True, default=str).encode())
    return h.hexdigest()
