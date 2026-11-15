"""Candidate scoring on D_dev -> OOF evaluator rows (P8 §4).

For one fitted candidate: encode every D_dev view (all checkpoints) with the frozen weights, score each scorable actor
against the candidate's D_fit clean reference bank with every registered scorer (raw semantic score, direction: higher =
more anomalous), join the evaluator-side label, and attach the MULTI_EVIDENCE_FLOW_V1 row computed PER FOLD (flow
reference fit on that fold's calibration side only). ``evaluate_candidate`` then runs the OOF evaluator for every
(scorer, mode) and returns metric rows carrying the selector inputs.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from mhguard.data_pipeline import multi_evidence_flow as MEF
from mhguard.view_v2 import adapters as AD
from mhguard.view_v2.scoring import flow_public_episode
from mhguard.view_v2.view_builder import AgentRoundGraphViewV2

from .encoders import encode_view
from .labels import CLEAN, LabelDataset
from .oof import aggregate_replicates, oof_evaluate
from .scorers import SCORER_IDS, NormalScorer, fit_all_scorers

NO_HISTORY = "NO_AUTHORED_HISTORY_THROUGH_CUTOFF"


def load_reference(fit_dir: Path) -> Tuple[np.ndarray, List[str], List[dict]]:
    z = np.load(Path(fit_dir) / "semantic_reference.npz")["z"]
    meta = json.loads((Path(fit_dir) / "semantic_reference_manifest.json").read_text(encoding="utf-8"))["rows"]
    if z.shape[0] != len(meta):
        raise ValueError("reference bank and manifest disagree")
    return z, [r["role"] for r in meta], meta


@torch.no_grad()
def encode_views(model: torch.nn.Module, relation: str, views: Sequence[AgentRoundGraphViewV2], device: str, family=None) -> List[dict]:
    """Family-aware encoding (MH cells / MLP baselines on the MH input; native Blind families on per-checkpoint Blind input)."""
    model.eval()
    out = []
    for v in views:
        z, sc, roles = encode_view(model, v, family=family, relation=relation, device=device)
        out.append({"view": v, "z": z, "scorable": sc, "roles": roles})
    return out


def candidate_rows(*, candidate_id: str, architecture_id: str, replicate_id: int, numeric_portfolio_id: str, model: torch.nn.Module,
                   relation: str, scorers: Mapping[str, NormalScorer], views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]],
                   labels: LabelDataset, device: str, namespace: str = "P8J1", family=None, timing: Optional[Dict[str, float]] = None) -> Dict[str, List[dict]]:
    """``timing`` (optional dict) receives encode seconds and per-scorer scoring seconds, measured separately (review B6)."""
    import time as _time
    rows: Dict[str, List[dict]] = {sid: [] for sid in scorers}
    t_enc, t_sc = 0.0, {sid: 0.0 for sid in scorers}
    for u in sorted(views_by_unit):
        if u not in labels:
            raise KeyError(f"no label record for unit {u}")
        cond, task, block = labels.condition(u), labels.task(u), labels.block(u)
        t0 = _time.perf_counter()
        encs = encode_views(model, relation, views_by_unit[u], device, family=family)
        t_enc += _time.perf_counter() - t0
        for enc in encs:
            v = enc["view"]
            for i, a in enumerate(v.actor_ids):
                base = {"candidate_id": candidate_id, "architecture_id": architecture_id, "replicate_id": replicate_id,
                        "numeric_portfolio_id": numeric_portfolio_id, "namespace": namespace, "unit_id": u, "task_id": task, "block_id": block,
                        "condition": cond, "actor_id": a, "checkpoint": int(v.checkpoint_index), "view_id": v.view_id, "role": enc["roles"][i],
                        "label": labels.label(u, a, int(v.checkpoint_index))}
                for sid, s in scorers.items():
                    if not enc["scorable"][i]:
                        raw, why = None, NO_HISTORY
                    else:
                        t1 = _time.perf_counter()
                        raw, why = s.score(enc["z"][i], enc["roles"][i])
                        t_sc[sid] += _time.perf_counter() - t1
                    rows[sid].append(dict(base, scorer_id=sid, raw_sem=raw, sem_reason=why))
    if timing is not None:
        timing["encode_seconds"] = t_enc
        timing["scorer_seconds"] = dict(t_sc)
    return rows


def consensus_index(views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]]) -> Dict[str, float]:
    """Evaluator-side agreement level of an episode: at its last checkpoint, each actor's mean unit embedding over its
    current-round sources (history sources if it was silent), then the mean pairwise cosine over actors with sources.
    Used only to split clean episodes into high / low consensus for the clean-FPR diagnostic (user question 2026-09-14);
    never a training input."""
    out: Dict[str, float] = {}
    for u, views in views_by_unit.items():
        v = max(views, key=lambda x: x.checkpoint_index)
        X = v.source_embedding_unit
        cur, hist = v.actor_current_source_indices.bags(), v.actor_history_source_indices.bags()
        vecs = []
        for i in range(v.n_actors):
            bag = list(cur[i]) or list(hist[i])
            if bag:
                m = X.index_select(0, torch.tensor(bag, dtype=torch.int64)).mean(dim=0)
                vecs.append(m / m.norm().clamp(min=1e-8))
        if len(vecs) < 2:
            out[u] = float("nan"); continue
        Z = torch.stack(vecs); S = Z @ Z.t(); n = Z.shape[0]
        out[u] = float((S.sum() - S.diagonal().sum()) / (n * (n - 1)))
    return out


def consensus_tags(index: Mapping[str, float], threshold: Optional[float] = None) -> Dict[str, Dict[str, Any]]:
    """{unit: {"consensus", "high"}}; the default threshold is the median over episodes with a defined index."""
    vals = sorted(v for v in index.values() if v == v)
    thr = float(np.median(vals)) if (threshold is None and vals) else (threshold if threshold is not None else float("nan"))
    return {u: {"consensus": v, "high": (v == v and v >= thr), "threshold": thr} for u, v in index.items()}


def flow_reference_from_fit(fit_clean_views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], task_of_unit: Mapping[str, int]) -> Dict[str, Any]:
    """The stage's Flow reference: UNCORRUPTED D_fit CLEAN episodes only (P8 YAML flow_estimator.reference_source: the 55
    candidate tasks in search, the 60 full-refit tasks after refit). D_dev clean is never a Flow reference."""
    public = {u: flow_public_episode(vs) for u, vs in fit_clean_views_by_unit.items()}
    obs = {u: MEF.observations(pe) for u, pe in public.items()}
    ref = MEF.fit_reference([{"episode_id": u, "source_kind": "clean", "task_id": int(task_of_unit[u]), "observations": obs[u]} for u in sorted(public)])
    return {"reference": ref, "reference_digest": MEF.reference_digest(ref), "n_episodes": len(public), "tasks": sorted({int(task_of_unit[u]) for u in public}),
            "source": "D_FIT_CLEAN_ONLY"}


def flow_index(views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], labels: LabelDataset, reference: Dict[str, Any]) -> Dict[str, Dict[Tuple[int, str], dict]]:
    """unit -> (checkpoint, actor) -> MULTI_EVIDENCE row scored against the D_fit reference. Fold-independent: the OOF
    evaluator takes the calibration side (other-12-task D_dev clean rows) from these same rows per fold. Computed once per
    stage reference, shared by every candidate/scorer/mode (review B4)."""
    ref = reference["reference"]
    out: Dict[str, Dict[Tuple[int, str], dict]] = {}
    for u in sorted(views_by_unit):
        obs = MEF.observations(flow_public_episode(views_by_unit[u]))
        kind = "clean" if labels.condition(u) == CLEAN else "query"
        out[u] = {(int(r["cp"]), r["actor"]): r for r in MEF.stamp(MEF.score(obs, ref), episode_id=u, task_id=labels.task(u), source_kind=kind)}
    return out


def flow_index_by_fold(views_by_unit, labels, fold_map, reference=None):
    """Compatibility shim: per-fold Flow references were retired (review B4). With ``reference`` given, returns the
    fold-independent index; without it raises so no caller silently fits a Flow reference on D_dev clean."""
    if reference is None:
        raise ValueError("Flow references are fit on D_fit clean only; pass reference=flow_reference_from_fit(...)")
    return flow_index(views_by_unit, labels, reference)


def attach_flow(rows: Sequence[dict], index: Mapping[str, Mapping[Tuple[int, str], Any]]) -> None:
    """Attach the Flow row per (unit, checkpoint, actor). Accepts the fold-independent index (row dicts) and, for old
    artifacts, the per-fold index ({fold: row}); the evaluator's ``flow_row`` handles both."""
    for r in rows:
        v = index.get(r["unit_id"], {}).get((r["checkpoint"], r["actor_id"]))
        if v is None:
            continue
        if isinstance(v, dict) and v and all(isinstance(k, str) and k.isdigit() for k in v):
            r["flow_by_fold"] = dict(v)
        else:
            r["flow"] = v


def row_keys(rows: Sequence[dict]) -> set:
    return {(r["unit_id"], r["actor_id"], int(r["checkpoint"])) for r in rows}


def assert_row_keys_equal(rows_by_method: Mapping[str, Sequence[dict]], expected: Optional[set] = None) -> Dict[str, int]:
    """Every method (candidate or comparator) must score the same (unit, actor, checkpoint) keys (review B6)."""
    keys = {m: row_keys(rows) for m, rows in rows_by_method.items()}
    ref = expected if expected is not None else next(iter(keys.values()))
    bad = {m: (len(k - ref), len(ref - k)) for m, k in keys.items() if k != ref}
    if bad:
        raise ValueError(f"row key sets differ from the expected (unit, actor, checkpoint) set: {bad}")
    return {m: len(k) for m, k in keys.items()}


def evaluate_candidate(rows_by_scorer: Mapping[str, Sequence[dict]], fold_map: Dict[str, Any], modes: Sequence[str] = ("SEM", "DUAL"),
                       support_min: Optional[Dict[str, int]] = None, latency_seconds: Optional[float] = None,
                       episode_tags: Optional[Mapping[str, Mapping[str, Any]]] = None) -> List[dict]:
    out = []
    for sid, rows in rows_by_scorer.items():
        if not rows:
            continue
        head = rows[0]
        for mode in modes:
            m = oof_evaluate(rows, fold_map, mode, support_min=support_min, episode_tags=episode_tags)
            out.append({"candidate_id": head["candidate_id"], "architecture_id": head["architecture_id"], "replicate_id": head["replicate_id"],
                        "numeric_portfolio_id": head["numeric_portfolio_id"], "namespace": head.get("namespace", "P8J1"), "scorer_id": sid,
                        "scoring_mode": mode, "latency": latency_seconds or 0.0, "metrics": {k: v for k, v in m.items() if k != "selector_row"},
                        "selector_row": m["selector_row"]})
    return out


def scorers_from_reference(fit_dir: Path, seed: int = 0, scorer_ids: Sequence[str] = SCORER_IDS, role_support_min: Optional[int] = None) -> Dict[str, NormalScorer]:
    z, roles, _ = load_reference(fit_dir)
    kw = {} if role_support_min is None else {"role_support_min": int(role_support_min)}
    return {k: v for k, v in fit_all_scorers(z, roles, seed=seed, **kw).items() if k in set(scorer_ids)}


__all__ = ["load_reference", "encode_views", "candidate_rows", "flow_reference_from_fit", "flow_index", "flow_index_by_fold", "attach_flow",
           "evaluate_candidate", "scorers_from_reference", "aggregate_replicates", "row_keys", "assert_row_keys_equal"]
