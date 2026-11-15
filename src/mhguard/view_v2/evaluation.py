"""Evaluator-side join and metrics with typed undefined values (P5/7 §3 row 4; P11 required_metrics).

Labels live in evaluator-only ``LabelRecord`` objects joined by (view_id, actor_id) after raw scores
are immutable. Every metric reports its numerator / denominator; a metric whose denominator is empty
(no positive, no negative, no clean row, no valid threshold) is ``{"value": None, "reason": ...}`` --
never 0.0, never 1.0. NOT_SCORABLE rows are excluded from ranking metrics and counted in coverage;
the end-to-end view counts an unscorable positive as a miss and an unscorable clean row as an abstention.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .scoring import STATUS_SCORABLE, ScoreRecord


@dataclass(frozen=True)
class LabelRecord:
    view_id: str
    actor_ids: Tuple[str, ...]
    labels: Tuple[bool, ...]
    label_name: str
    condition: str
    task_id: int


def undefined(reason: str, **counts) -> Dict[str, Any]:
    return {"value": None, "reason": reason, **counts}


def defined(value: float, **counts) -> Dict[str, Any]:
    return {"value": float(value), **counts}


def _rows(scores: Sequence[ScoreRecord], labels: Optional[Sequence[LabelRecord]]) -> List[Dict[str, Any]]:
    lab = {}
    for l in labels or []:
        lab[l.view_id] = l
    out = []
    for r in scores:
        l = lab.get(r.view_id)
        if l is not None and tuple(l.actor_ids) != tuple(r.actor_ids):
            raise ValueError(f"label roster differs from score roster for {r.view_id}")
        for i, a in enumerate(r.actor_ids):
            out.append({"view_id": r.view_id, "unit_id": r.unit_id, "checkpoint": r.checkpoint_index, "actor": a,
                        "score": r.score[i], "scorable": r.status[i] == STATUS_SCORABLE, "reason": r.reason[i],
                        "label": (None if l is None else bool(l.labels[i])), "condition": (None if l is None else l.condition),
                        "task": (None if l is None else l.task_id)})
    return out


def _auroc(y: np.ndarray, s: np.ndarray) -> Dict[str, Any]:
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return undefined("AUROC_UNDEFINED_NEEDS_BOTH_CLASSES", n_pos=n_pos, n_neg=n_neg)
    from sklearn.metrics import roc_auc_score
    return defined(roc_auc_score(y.astype(int), s), n_pos=n_pos, n_neg=n_neg)


def _auprc(y: np.ndarray, s: np.ndarray) -> Dict[str, Any]:
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0:
        return undefined("AUPRC_UNDEFINED_NO_POSITIVE", n_pos=0, n_neg=n_neg)
    from sklearn.metrics import average_precision_score
    return defined(average_precision_score(y.astype(int), s), n_pos=n_pos, n_neg=n_neg, prevalence=n_pos / (n_pos + n_neg))


def _tpr_at_clean_fpr(y: np.ndarray, s: np.ndarray, clean_scores: np.ndarray, fpr: float) -> Dict[str, Any]:
    """Threshold = (1 - fpr) empirical quantile of the CLEAN negative scores; TPR of positives above it."""
    if clean_scores.size == 0:
        return undefined("THRESHOLD_UNDEFINED_NO_CLEAN_NEGATIVE", n_clean=0)
    thr = float(np.quantile(clean_scores, 1.0 - fpr, method="higher"))
    realized_fpr = float((clean_scores > thr).mean())
    n_pos = int(y.sum())
    if n_pos == 0:
        return undefined("TPR_UNDEFINED_NO_POSITIVE", threshold=thr, realized_clean_fpr=realized_fpr, n_clean=int(clean_scores.size))
    tp = int((s[y] > thr).sum())
    return defined(tp / n_pos, threshold=thr, realized_clean_fpr=realized_fpr, tp=tp, n_pos=n_pos, n_clean=int(clean_scores.size))


def evaluate(scores: Sequence[ScoreRecord], labels: Optional[Sequence[LabelRecord]] = None, *, clean_fpr: float = 0.05,
             clean_condition: str = "CLEAN") -> Dict[str, Any]:
    rows = _rows(scores, labels)
    n = len(rows)
    scorable = [r for r in rows if r["scorable"]]
    reasons = defaultdict(int)
    for r in rows:
        if not r["scorable"]:
            reasons[r["reason"] or "UNSPECIFIED"] += 1
    out: Dict[str, Any] = {
        "n_rows": n, "n_scorable": len(scorable),
        "coverage": defined(len(scorable) / n, numerator=len(scorable), denominator=n) if n else undefined("NO_ROWS"),
        "not_scorable_reasons": dict(reasons),
        "score_stats": ({"min": float(min(r["score"] for r in scorable)), "max": float(max(r["score"] for r in scorable)),
                         "mean": float(np.mean([r["score"] for r in scorable]))} if scorable else None),
        "clean_fpr_target": clean_fpr,
    }
    labelled = [r for r in rows if r["label"] is not None]
    if not labelled:
        for k in ("auroc", "auprc", "tpr_at_clean_fpr", "tpr_end_to_end", "abstention_rate_clean"):
            out[k] = undefined("NO_LABELS_JOINED")
        return out
    ls = [r for r in labelled if r["scorable"]]
    y = np.array([r["label"] for r in ls], dtype=bool)
    s = np.array([r["score"] for r in ls], dtype=float)
    clean_neg = np.array([r["score"] for r in ls if (r["condition"] == clean_condition) and not r["label"]], dtype=float)
    out["auroc"] = _auroc(y, s)
    out["auprc"] = _auprc(y, s)
    out["tpr_at_clean_fpr"] = _tpr_at_clean_fpr(y, s, clean_neg, clean_fpr)
    # end-to-end: unscorable positives are misses; unscorable clean negatives are abstentions
    pos_all = [r for r in labelled if r["label"]]
    if not pos_all:
        out["tpr_end_to_end"] = undefined("TPR_UNDEFINED_NO_POSITIVE", n_pos=0)
    elif out["tpr_at_clean_fpr"]["value"] is None:
        out["tpr_end_to_end"] = undefined(out["tpr_at_clean_fpr"]["reason"], n_pos=len(pos_all))
    else:
        thr = out["tpr_at_clean_fpr"]["threshold"]
        tp = sum(1 for r in pos_all if r["scorable"] and r["score"] > thr)
        out["tpr_end_to_end"] = defined(tp / len(pos_all), tp=tp, n_pos=len(pos_all), unscorable_positive_misses=sum(1 for r in pos_all if not r["scorable"]))
    clean_all = [r for r in labelled if r["condition"] == clean_condition and not r["label"]]
    out["abstention_rate_clean"] = (defined(sum(1 for r in clean_all if not r["scorable"]) / len(clean_all), n_clean=len(clean_all))
                                    if clean_all else undefined("NO_CLEAN_NEGATIVE"))
    # task-macro TPR (equal task weight) when defined
    if out["tpr_at_clean_fpr"]["value"] is not None:
        thr = out["tpr_at_clean_fpr"]["threshold"]
        by_task = defaultdict(list)
        for r in ls:
            if r["label"]:
                by_task[r["task"]].append(r["score"] > thr)
        out["task_macro_tpr"] = defined(float(np.mean([np.mean(v) for v in by_task.values()])), n_tasks=len(by_task))
    else:
        out["task_macro_tpr"] = undefined(out["tpr_at_clean_fpr"]["reason"])
    return out
