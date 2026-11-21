# Paper map (MH-Guard): Appendix D, Hyperparameter selection -- J, the eligibility gate and the tie rule.
"""Selection rules (P8 operating document §5–§6) with the review-B1/B2/B3 corrections.

* Inputs are evaluator metric rows only (no row-level truth, no comparator rows: the COMPARATOR namespace is refused).
* Missing/None/NaN metrics make a row ineligible (typed reason), never 0 or 1 by default.
* Replicate completeness is a precondition of every selection step: rows whose required replicate set is incomplete
  make the step PENDING (distinct from NO_ELIGIBLE_CONFIG); nothing is selected from a partial seed set.
* Scorer / scoring mode are scoring identities, not retraining identities: the six finalists are the best scoring
  variant of six DIFFERENT (architecture, numeric portfolio) training configurations.
* The canonical tie key ends with (candidate, portfolio, scorer, mode) so the input order never decides a winner.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import os as _os
# Metric version 2 (user decision 2026-10-13): the Role-confusion family of the four-family metrics is selectable. Default = the historical v1
# id, so every recorded evaluation stays reproducible; the v2 + targeted family (P11) is selected with MHGUARD_ROLE_FAMILY_ID=...V2.
ROLE_FAMILY_V1 = "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1"
ROLE_FAMILY_V2 = "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2"
ROLE_FAMILY_ID = _os.environ.get("MHGUARD_ROLE_FAMILY_ID", ROLE_FAMILY_V1)
if ROLE_FAMILY_ID not in (ROLE_FAMILY_V1, ROLE_FAMILY_V2):
    raise ValueError(f"MHGUARD_ROLE_FAMILY_ID must be the v1 or v2 Role-confusion family id, got {ROLE_FAMILY_ID!r}")
METRIC_VERSION = "p8j1-four-family-metrics-v2-role-family-switch-20261013"
FAMILIES = ("TASK_CONDITIONED_TRUTH_EXCLUSION_V1", ROLE_FAMILY_ID,
            "SELECTIVE_INFORMATION_DISTORTION_V1", "DIVISION_OF_LABOR_COLLUSION_V1")
ELIGIBILITY = {"clean_role_macro_fpr_max": 0.07, "per_role_fpr_max_where_support_sufficient": 0.10, "scorable_coverage_min": 0.95}
TIE_TOLERANCE_J = 0.01
REQUIRED_REPLICATES = {"P8_1_CORE": (0, 1), "P8_2_NUMERIC": (0, 1), "P8_3_SEED": (0, 1, 2, 3, 4), "ABLATION": (0, 1, 2, 3, 4),
                       "BASELINE": (0, 1, 2), "BASELINE_SEED": (0, 1, 2, 3, 4)}   # P8_4_REFIT superseded 2026-09-14; comparator rules per review F03
NEURAL_COMPARATOR_FAMILIES = ("NATIVE_BLINDGUARD", "NATIVE_G_SAFEGUARD", "EGO_ONLY_MLP", "TYPED_ARC_MLP", "ROLE_AWARE_BLIND_EXTENSION")
REQUIRED_KEYS = ("candidate_id", "architecture_id", "tpr", "macro_ap", "clean_role_macro_fpr", "per_role_fpr", "coverage_overall", "coverage_per_family")


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def J(tpr: Dict[str, float]) -> float:
    t = [float(tpr[f]) for f in FAMILIES]
    return 0.75 * sum(t) / 4.0 + 0.25 * min(t)


def eligible(row: Dict[str, Any]) -> Dict[str, Any]:
    reasons = []
    missing = [k for k in REQUIRED_KEYS if k not in row]
    if missing:
        return {"eligible": False, "reasons": [f"ROW_KEYS_MISSING:{','.join(missing)}"]}
    if row.get("replicates_complete") is False:
        reasons.append(f"REPLICATES_INCOMPLETE:{row.get('pending_reason', '')}")
    if row.get("technically_excluded_replicates"):
        reasons.append(f"REPLICATES_TECHNICALLY_EXCLUDED:{list(row['technically_excluded_replicates'])}")
    for f in FAMILIES:
        if not _finite(row["tpr"].get(f)):
            reasons.append(f"TPR_UNDEFINED:{f}")
    if not _finite(row["macro_ap"]):
        reasons.append("MACRO_AP_UNDEFINED")
    if not _finite(row["clean_role_macro_fpr"]):
        reasons.append("CLEAN_FPR_UNDEFINED")
    elif row["clean_role_macro_fpr"] > ELIGIBILITY["clean_role_macro_fpr_max"]:
        reasons.append("CLEAN_ROLE_MACRO_FPR_ABOVE_0.07")
    for role, (fpr, supported) in row.get("per_role_fpr", {}).items():
        if supported and (not _finite(fpr) or fpr > ELIGIBILITY["per_role_fpr_max_where_support_sufficient"]):
            reasons.append(f"ROLE_FPR_ABOVE_0.10:{role}")
    if not _finite(row["coverage_overall"]):
        reasons.append("COVERAGE_UNDEFINED")
    elif row["coverage_overall"] < ELIGIBILITY["scorable_coverage_min"]:
        reasons.append("COVERAGE_OVERALL_BELOW_0.95")
    for f in FAMILIES:
        c = row["coverage_per_family"].get(f)
        if not _finite(c):
            reasons.append(f"COVERAGE_FAMILY_UNDEFINED:{f}")
        elif c < ELIGIBILITY["scorable_coverage_min"]:
            reasons.append(f"COVERAGE_FAMILY_BELOW_0.95:{f}")
    return {"eligible": not reasons, "reasons": reasons}


def _tie_key(row: Dict[str, Any]):
    return (-float(row["macro_ap"]), float(row.get("seed_dispersion") or 0.0), float(row.get("latency") or 0.0),
            row["candidate_id"], str(row.get("numeric_portfolio_id")), str(row.get("scorer_id")), str(row.get("scoring_mode")))


def _guard(rows: Sequence[Dict[str, Any]], namespace: str = "P8J1") -> None:
    """MH selection steps accept only P8J1 rows; the comparator selection (select_baselines) only COMPARATOR rows. The two
    never mix in one call, and no caller may relabel a namespace to pass this guard (review F02/F03)."""
    bad = sorted({str(r.get("namespace", "P8J1")) for r in rows if str(r.get("namespace", "P8J1")) != namespace})
    if bad:
        raise PermissionError(f"rows of namespace {bad} never enter the {namespace} selection (separate namespaces)")


def pending(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [{"candidate_id": r["candidate_id"], "numeric_portfolio_id": r.get("numeric_portfolio_id"), "scorer_id": r.get("scorer_id"),
             "scoring_mode": r.get("scoring_mode"), "reason": r.get("pending_reason")} for r in rows if r.get("replicates_complete") is False]


def rank(rows: Sequence[Dict[str, Any]], namespace: str = "P8J1") -> List[Dict[str, Any]]:
    """Sort by J descending; within a J band of 0.01 apply macro AP -> seed dispersion -> latency -> canonical ids.
    The same eligibility, J and tie policy serves both namespaces; ``namespace`` only says which rows may be present."""
    _guard(rows, namespace)
    scored = []
    for r in rows:
        e = eligible(r)
        scored.append(dict(r, J=(J(r["tpr"]) if e["eligible"] or all(_finite(r["tpr"].get(f)) for f in FAMILIES) else float("nan")),
                           eligible=e["eligible"], ineligibility=e["reasons"]))
    elig = [r for r in scored if r["eligible"]]
    elig.sort(key=lambda r: (-r["J"], _tie_key(r)))
    out: List[Dict[str, Any]] = []
    i = 0
    while i < len(elig):
        band = [elig[i]]
        j = i + 1
        while j < len(elig) and elig[i]["J"] - elig[j]["J"] <= TIE_TOLERANCE_J:
            band.append(elig[j]); j += 1
        band.sort(key=_tie_key)
        out.extend(band)
        i = j
    return out + sorted([r for r in scored if not r["eligible"]], key=lambda r: (r["candidate_id"], str(r.get("numeric_portfolio_id")), str(r.get("scorer_id")), str(r.get("scoring_mode"))))


def best_per_training_config(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Each (architecture, numeric portfolio) keeps its best eligible scoring variant (scorer, mode)."""
    best: Dict[tuple, Dict[str, Any]] = {}
    for r in rank(rows):
        if not r["eligible"]:
            continue
        k = (r["architecture_id"], str(r.get("numeric_portfolio_id")))
        if k not in best:
            best[k] = r
    return list(best.values())


def best_per_architecture(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    best: Dict[str, Dict[str, Any]] = {}
    for r in rank(rows):
        if r["eligible"] and r["architecture_id"] not in best:
            best[r["architecture_id"]] = r
    return list(best.values())


def retain_eight(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    _guard(rows)
    pend = pending(rows)
    if pend:
        return {"retained": [], "outcome": "PENDING", "pending": pend}
    per_arch = [r for r in rank(best_per_architecture(rows)) if r["eligible"]]
    if not per_arch:
        return {"retained": [], "outcome": "NO_ELIGIBLE_CONFIG"}
    retained = [r["architecture_id"] for r in per_arch[:4]]
    for f in FAMILIES:
        top = sorted(per_arch, key=lambda r: (-r["tpr"][f], _tie_key(r)))[0]["architecture_id"]
        if top not in retained and len(retained) < 8:
            retained.append(top)
    for r in per_arch:
        if len(retained) >= 8:
            break
        if r["architecture_id"] not in retained:
            retained.append(r["architecture_id"])
    return {"retained": retained[:8], "outcome": "RETAINED", "rule": "TOP4_J_THEN_PER_FAMILY_TPR_THEN_FILL_BY_J"}


def six_finalists(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    _guard(rows)
    pend = pending(rows)
    if pend:
        return {"finalists": [], "finalist_rows": [], "outcome": "PENDING", "pending": pend}
    ranked = rank(best_per_training_config(rows))
    ranked = [r for r in ranked if r["eligible"]]
    if not ranked:
        return {"finalists": [], "finalist_rows": [], "outcome": "NO_ELIGIBLE_CONFIG"}
    top = ranked[:6]
    return {"finalists": [r["candidate_id"] + "|" + str(r.get("numeric_portfolio_id")) for r in top],
            "finalist_rows": [{"candidate_id": r["candidate_id"], "numeric_portfolio_id": r.get("numeric_portfolio_id"), "scorer_id": r.get("scorer_id"),
                               "scoring_mode": r.get("scoring_mode"), "J": r["J"]} for r in top],
            "outcome": "SELECTED", "unique_training_configurations": len({(r["architecture_id"], str(r.get("numeric_portfolio_id"))) for r in top})}


def _method_base(candidate_id: str) -> str:
    return str(candidate_id).split("|EXT:")[0]


def select_baselines(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Comparator configuration selection (review F02): within each comparator family, the configurations compete under
    exactly the MH eligibility (clean role-macro FPR <= .07, role FPR <= .10 where supported, coverage >= .95, all four
    TPRs defined, complete replicates), J and tie rules; the best eligible scoring variant (native primary or an
    extension of the same weights) names the family's selected configuration. A family with no eligible configuration is
    reported as NO_ELIGIBLE_BASELINE with its best-effort ineligible row shown separately, never promoted."""
    _guard(rows, "COMPARATOR")
    pend = pending(rows)
    if pend:
        return {"outcome": "PENDING", "pending": pend, "best_config_by_family": {}, "no_eligible_families": [], "best_effort_ineligible": {}}
    ranked = rank(rows, namespace="COMPARATOR")
    fams = sorted({_method_base(r["candidate_id"]) for r in rows})
    best: Dict[str, Dict[str, Any]] = {}
    for r in ranked:
        fam = _method_base(r["candidate_id"])
        if r["eligible"] and fam not in best:
            best[fam] = {"config_id": str(r.get("numeric_portfolio_id")), "candidate_id": r["candidate_id"], "scorer_id": r.get("scorer_id"),
                         "scoring_mode": r.get("scoring_mode"), "J": r["J"], "replicate_ids": r.get("replicate_ids")}
    no_elig = [f for f in fams if f not in best]
    effort: Dict[str, Dict[str, Any]] = {}
    for f in no_elig:
        cands = [r for r in ranked if _method_base(r["candidate_id"]) == f]
        cands.sort(key=lambda r: (-(r["macro_ap"] if _finite(r.get("macro_ap")) else -1.0), r["candidate_id"], str(r.get("numeric_portfolio_id"))))
        if cands:
            r = cands[0]
            effort[f] = {"config_id": str(r.get("numeric_portfolio_id")), "candidate_id": r["candidate_id"], "scorer_id": r.get("scorer_id"), "scoring_mode": r.get("scoring_mode"),
                         "macro_ap": r.get("macro_ap"), "ineligibility": r["ineligibility"], "status": "BEST_EFFORT_INELIGIBLE_NOT_SELECTED"}
    return {"outcome": ("SELECTED" if best else "NO_ELIGIBLE_BASELINE"), "best_config_by_family": best, "no_eligible_families": no_elig,
            "best_effort_ineligible": effort, "rule": "SAME_ELIGIBILITY_J_AND_TIE_POLICY_AS_MH_WITHIN_EACH_COMPARATOR_FAMILY"}


def _relation_of(row: Dict[str, Any]) -> str:
    if row.get("relation"):
        return row["relation"]
    parts = row["candidate_id"].split("_")
    return parts[1] if len(parts) == 6 and parts[0] == "P8J1" else "UNKNOWN"


def terminal(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    _guard(rows)
    pend = pending(rows)
    if pend:
        return {"scientific_outcome": "PENDING", "completion_status": "INCOMPLETE", "selected_variant": None, "pending": pend}
    ranked = [r for r in rank(rows) if r["eligible"]]
    if not ranked:
        return {"scientific_outcome": "NO_ELIGIBLE_CONFIG", "completion_status": "COMPLETE", "selected_variant": None}
    w = ranked[0]
    reps = sorted(w.get("replicate_ids") or [])
    if reps != [0, 1, 2, 3, 4]:
        return {"scientific_outcome": "PENDING", "completion_status": "INCOMPLETE", "selected_variant": None,
                "pending": [{"candidate_id": w["candidate_id"], "reason": f"five replicates required, have {reps}"}]}
    return {"scientific_outcome": "SELECTED", "completion_status": "COMPLETE", "selected_variant": "P8J1_WINNER",
            "selected_configuration": {"candidate_id": w["candidate_id"], "numeric_portfolio_id": w.get("numeric_portfolio_id"),
                                       "scorer_id": w.get("scorer_id"), "scoring_mode": w.get("scoring_mode"),
                                       "five_seed_replicate_ids": reps, "deployment_replicate": 0},
            "r1_independent_contribution": ("NOT_DEMONSTRATED" if _relation_of(w) == "R0" else "TO_BE_ESTABLISHED_BY_MATCHED_ABLATION"),
            "flow_branch_incremental_value": ("NEGATIVE_RESULT" if w.get("scoring_mode") == "SEM" else "TO_BE_ESTABLISHED")}
