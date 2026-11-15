"""Contribution tables from the evaluator metrics (review of 2026-09-14: 'did the recipe contribute to detecting the four
attacks?'). Two tables, both from real-attack D_dev metrics, never from monitor losses or similarity:

* C-axis contrasts: for every (R, P, L, F, scorer, mode) the per-family TPR of the four corruption recipes, and the
  difference of ROLE / PAIR / MIX against GAUSS with the same everything-else; summary = mean difference and sign counts
  over the 12 (R, P, L, F) groups per scorer/mode.
* Ablation pairs: the selected combination (P8.4 refit) against each matched ablation, per family TPR / J deltas.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .selector import FAMILIES, J

C_LEVELS = ("GAUSS", "ROLE", "PAIR", "MIX")


def _parts(candidate_id: str) -> Optional[Dict[str, str]]:
    p = candidate_id.split("|")[0].split("_")
    if len(p) != 6 or p[0] != "P8J1":
        return None
    return {"R": p[1], "P": p[2], "C": p[3], "L": p[4], "F": p[5]}


def _j(tpr: Dict[str, Optional[float]]) -> Optional[float]:
    return J(tpr) if all(tpr.get(f) is not None for f in FAMILIES) else None


def c_axis_contrasts(selector_rows: Sequence[dict], reference: str = "GAUSS") -> Dict[str, Any]:
    groups: Dict[tuple, Dict[str, dict]] = {}
    for r in selector_rows:
        p = _parts(r["candidate_id"])
        if p is None or r.get("namespace") == "COMPARATOR" or r.get("placeholder") or r.get("scorer_id") is None:
            continue                                                    # placeholders (no completed replicate) carry no metrics
        key = (p["R"], p["P"], p["L"], p["F"], r.get("scorer_id"), r.get("scoring_mode"), str(r.get("numeric_portfolio_id")))
        groups.setdefault(key, {})[p["C"]] = r
    rows, agg = [], {}
    for key, by_c in sorted(groups.items()):
        if reference not in by_c:
            continue
        ref = by_c[reference]
        for c, row in by_c.items():
            if c == reference:
                continue
            deltas = {f: (None if row["tpr"].get(f) is None or ref["tpr"].get(f) is None else row["tpr"][f] - ref["tpr"][f]) for f in FAMILIES}
            jd = None if _j(row["tpr"]) is None or _j(ref["tpr"]) is None else _j(row["tpr"]) - _j(ref["tpr"])
            rows.append({"R": key[0], "P": key[1], "L": key[2], "F": key[3], "scorer_id": key[4], "scoring_mode": key[5], "numeric_portfolio_id": key[6], "C": c,
                         "tpr": dict(row["tpr"]), "tpr_reference": dict(ref["tpr"]), "delta_tpr_vs_reference": deltas, "delta_J_vs_reference": jd,
                         "delta_clean_fpr_vs_reference": (None if row.get("clean_role_macro_fpr") is None or ref.get("clean_role_macro_fpr") is None
                                                          else row["clean_role_macro_fpr"] - ref["clean_role_macro_fpr"]),
                         "delta_clean_fpr_high_consensus_vs_reference": (None if row.get("clean_fpr_high_consensus") is None or ref.get("clean_fpr_high_consensus") is None
                                                                         else row["clean_fpr_high_consensus"] - ref["clean_fpr_high_consensus"]),
                         "clean_fpr_high_vs_low_consensus": {"candidate": (row.get("clean_fpr_high_consensus"), row.get("clean_fpr_low_consensus")),
                                                             "reference": (ref.get("clean_fpr_high_consensus"), ref.get("clean_fpr_low_consensus"))},
                         "replicates": {"candidate": row.get("replicate_ids"), "reference": ref.get("replicate_ids")}})
            a = agg.setdefault((key[4], key[5], c), {f: [] for f in FAMILIES} | {"J": []})
            for f in FAMILIES:
                if deltas[f] is not None:
                    a[f].append(deltas[f])
            if jd is not None:
                a["J"].append(jd)
    summary = []
    for (sid, mode, c), a in sorted(agg.items()):
        summary.append({"scorer_id": sid, "scoring_mode": mode, "C": c, "reference": reference, "n_groups": len(a["J"]), "n_groups_by_family": {f: len(a[f]) for f in FAMILIES},
                        "mean_delta_tpr": {f: (float(np.mean(a[f])) if a[f] else None) for f in FAMILIES},
                        "positive_groups": {f: (int(np.sum(np.array(a[f]) > 0)) if a[f] else None) for f in FAMILIES},
                        "mean_delta_J": (float(np.mean(a["J"])) if a["J"] else None), "positive_J_groups": (int(np.sum(np.array(a["J"]) > 0)) if a["J"] else None)})
    return {"schema": "mhguard-p8-c-axis-contrasts-v1", "reference_recipe": reference, "n_pairs": len(rows), "pairs": rows, "summary": summary,
            "reading": "positive delta = the recipe raised that family's real-attack TPR with the same R, P, L, F, scorer, mode and numeric; contribution claims rest on this table and the ablation pairs, not on similarity"}


def ablation_pairs(parent_rows: Sequence[dict], ablation_rows: Sequence[dict]) -> Dict[str, Any]:
    """parent_rows: P8.4 refit selector rows of the winner (per scorer/mode); ablation_rows: ABLATION stage selector rows
    whose candidate_id is '<parent>|ABL:<name>'."""
    parent = {(r.get("scorer_id"), r.get("scoring_mode")): r for r in parent_rows}
    out = []
    for r in ablation_rows:
        cid = r["candidate_id"]
        if "|ABL:" not in cid:
            continue
        name = cid.split("|ABL:")[1]
        p = parent.get((r.get("scorer_id"), r.get("scoring_mode")))
        if p is None:
            continue
        out.append({"ablation": name, "scorer_id": r.get("scorer_id"), "scoring_mode": r.get("scoring_mode"),
                    "tpr_parent": dict(p["tpr"]), "tpr_ablation": dict(r["tpr"]),
                    "delta_tpr_ablation_minus_parent": {f: (None if r["tpr"].get(f) is None or p["tpr"].get(f) is None else r["tpr"][f] - p["tpr"][f]) for f in FAMILIES},
                    "J_parent": _j(p["tpr"]), "J_ablation": _j(r["tpr"]),
                    "delta_J": (None if _j(r["tpr"]) is None or _j(p["tpr"]) is None else _j(r["tpr"]) - _j(p["tpr"])),
                    "replicates": {"parent": p.get("replicate_ids"), "ablation": r.get("replicate_ids")},
                    "replicates_complete": {"parent": p.get("replicates_complete"), "ablation": r.get("replicates_complete")}, "same_seed_bundle_as_parent": True})
    return {"schema": "mhguard-p8-ablation-pairs-v1", "n": len(out), "pairs": out,
            "reading": "negative delta_J = removing the component hurt real-attack detection; per family deltas show which attack the component served"}
