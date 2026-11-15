"""Comparator harness: baselines and non-neural comparators evaluated on the SAME D_dev rows, fold map and OOF
evaluator as the candidates, in a separate namespace that the selector refuses (selector.rank raises on it).

Sources of comparator rows:
* ScoreRecords from the P5/7 native ports (G-Safeguard sigmoid probability, BlindGuard negative mean contextual cosine);
* any encoder producing (z, scorable, roles) per view (ego-only MLP, typed-arc MLP, role-aware Blind extension,
  native Blind embedding) scored with the registered normal-model scorers against the encoder's own clean bank;
* non-neural document scorers (TF-IDF role LR, clean TF-IDF novelty, raw MiniLM role kNN, role-pair arc kNN).
Exact comparator bindings (models, projections, numeric configurations, seeds, calibration) are DRAFT until ratified.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from mhguard.view_v2.scoring import SCORE_DIRECTION, ScoreRecord
from mhguard.view_v2.view_builder import AgentRoundGraphViewV2

from .baselines import BINDING_STATUS
from .ddev import evaluate_candidate
from .labels import LabelDataset
from .oof import aggregate_replicates
from .scorers import SCORER_IDS, NormalScorer, fit_all_scorers
from .selector import FAMILIES, J, eligible

NAMESPACE = "COMPARATOR"
EncodeFn = Callable[[AgentRoundGraphViewV2], Tuple[np.ndarray, np.ndarray, List[str]]]   # view -> (z [N,d], scorable [N] bool, roles [N])


def _base(method_id: str, replicate_id: int, numeric_id: str, labels: LabelDataset, u: str, v: AgentRoundGraphViewV2, i: int, role: str) -> dict:
    a = v.actor_ids[i]
    return {"candidate_id": method_id, "architecture_id": method_id, "replicate_id": replicate_id, "numeric_portfolio_id": numeric_id, "namespace": NAMESPACE,
            "unit_id": u, "task_id": labels.task(u), "block_id": labels.block(u), "condition": labels.condition(u), "actor_id": a,
            "checkpoint": int(v.checkpoint_index), "view_id": v.view_id, "role": role, "label": labels.label(u, a, int(v.checkpoint_index))}


NATIVE_SCORER_IDS = {"NATIVE_BLINDGUARD": "BG_EQ7_CONTEXTUAL", "NATIVE_G_SAFEGUARD": "GS_SIGMOID"}
EXT_SEP = "|EXT:"
CALIBRATION_POLICY = {"SEM": "OOF_ROLE_CONDITIONED_CLEAN_FPR_LE_0.07", "DUAL": "OOF_ROLE_CONDITIONED_CLEAN_FPR_LE_0.07+FLOW_MIN_P_FUSION"}


def method_base(candidate_id: str) -> str:
    return str(candidate_id).split(EXT_SEP)[0]


def method_identity(candidate_id: str, scorer_id: Optional[str] = None, scoring_mode: Optional[str] = None) -> Dict[str, Any]:
    """Review F01/F05 (2026-09-14): the reported name must say which detector produced the score. ``NATIVE_PRIMARY`` = the
    method's own score (BlindGuard Eq. 7 contextual cosine; G-Safeguard sigmoid); ``EXT:FLOW`` = that score fused with
    MULTI_EVIDENCE_FLOW_V1; ``EXT:ROLE_BANK`` = the method's encoder scored by our role-conditioned normal-reference
    scorers; ``PRIMARY`` = a method whose only score path is the reference bank (MLPs, role-aware Blind); ``NON_NEURAL``."""
    base = method_base(candidate_id)
    ext = str(candidate_id)[len(base) + len(EXT_SEP):] if EXT_SEP in str(candidate_id) else None
    if base in NATIVE_SCORER_IDS:
        variant = "NATIVE_PRIMARY" if ext is None else f"EXT:{ext}"
    elif base in ("EGO_ONLY_MLP", "TYPED_ARC_MLP", "ROLE_AWARE_BLIND_EXTENSION"):
        variant = "PRIMARY_ROLE_BANK" if ext is None else f"EXT:{ext}"
    else:
        variant = "NON_NEURAL" if ext is None else f"EXT:{ext}"
    return {"method_id": base, "method_variant": variant, "candidate_id": str(candidate_id), "raw_scorer_id": scorer_id,
            "native_score": scorer_id in NATIVE_SCORER_IDS.values(), "flow_extension": scoring_mode == "DUAL",
            "calibration_policy": CALIBRATION_POLICY.get(scoring_mode or "", None)}


def rows_from_score_records(records: Sequence[ScoreRecord], views_by_id: Mapping[str, Tuple[str, AgentRoundGraphViewV2]], labels: LabelDataset, *,
                            method_id: str, replicate_id: int = 0, numeric_id: str = "UNBOUND", scorer_id: str = "NATIVE") -> Dict[str, List[dict]]:
    """Native scores enter as ``raw_sem`` (higher = more anomalous, as every ScoreRecord declares) under ``scorer_id``
    (BG_EQ7_CONTEXTUAL / GS_SIGMOID for the two native comparators)."""
    rows = []
    for r in records:
        if r.score_direction != SCORE_DIRECTION:
            raise ValueError(f"score direction must be {SCORE_DIRECTION}")
        u, v = views_by_id[r.view_id]
        for i, a in enumerate(r.actor_ids):
            role = v.role_vocabulary[int(v.actor_public_role_index[i])]
            rows.append(dict(_base(method_id, replicate_id, numeric_id, labels, u, v, i, role), scorer_id=scorer_id,
                             raw_sem=(float(r.score[i]) if r.scorable_mask[i] else None), sem_reason=(None if r.scorable_mask[i] else r.reason[i])))
    return {scorer_id: rows}


def bank_from_encoder(encode: EncodeFn, views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], units: Sequence[str], max_cp: int = 2
                      ) -> Tuple[np.ndarray, List[str]]:
    """Earliest and last scorable checkpoint per clean fit unit, same rule as driver.reference_rows."""
    zs, roles = [], []
    for u in units:
        enc = [(v, ) + tuple(encode(v)) for v in sorted(views_by_unit[u], key=lambda x: x.checkpoint_index)]
        enc = [e for e in enc if e[2].any()]
        chosen = enc[:1] + enc[-1:] if len(enc) > 1 else enc
        for v, z, sc, rl in chosen[:max_cp]:
            for i in range(len(v.actor_ids)):
                if sc[i]:
                    zs.append(np.asarray(z[i], dtype=np.float32)); roles.append(rl[i])
    return (np.stack(zs) if zs else np.zeros((0, 1), dtype=np.float32)), roles


def rows_from_encoder(encode: EncodeFn, bank: Tuple[np.ndarray, List[str]], views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]],
                      labels: LabelDataset, *, method_id: str, replicate_id: int = 0, numeric_id: str = "UNBOUND",
                      scorer_ids: Sequence[str] = SCORER_IDS, seed: int = 0, role_support_min: Optional[int] = None) -> Dict[str, List[dict]]:
    kw = {} if role_support_min is None else {"role_support_min": int(role_support_min)}
    scorers = {k: v for k, v in fit_all_scorers(bank[0], bank[1], seed=seed, **kw).items() if k in set(scorer_ids)}
    rows: Dict[str, List[dict]] = {sid: [] for sid in scorers}
    for u in sorted(views_by_unit):
        for v in views_by_unit[u]:
            z, sc, rl = encode(v)
            for i in range(len(v.actor_ids)):
                base = _base(method_id, replicate_id, numeric_id, labels, u, v, i, rl[i])
                for sid, s in scorers.items():
                    raw, why = (s.score(np.asarray(z[i]), rl[i]) if sc[i] else (None, "NO_AUTHORED_HISTORY_THROUGH_CUTOFF"))
                    rows[sid].append(dict(base, scorer_id=sid, raw_sem=raw, sem_reason=why))
    return rows


def rows_from_documents(score: Callable[[Any], Optional[float]], docs: Sequence[Any], views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]],
                        labels: LabelDataset, *, method_id: str, replicate_id: int = 0, numeric_id: str = "UNBOUND") -> Dict[str, List[dict]]:
    """docs carry unit_id, actor_id, role and checkpoint (nonneural.ActorDoc); the score is the raw document score."""
    rows = []
    for d in docs:
        u = d.unit_id
        v = next(x for x in views_by_unit[u] if int(x.checkpoint_index) == int(d.checkpoint))
        i = list(v.actor_ids).index(d.actor_id)
        s = score(d)
        rows.append(dict(_base(method_id, replicate_id, numeric_id, labels, u, v, i, d.role), scorer_id="DOCUMENT",
                         raw_sem=(None if s is None else float(s)), sem_reason=(None if s is not None else "COMPARATOR_SUPPORT_MISSING")))
    return {"DOCUMENT": rows}


def evaluate_comparator(rows_by_scorer: Mapping[str, Sequence[dict]], fold_map: Dict[str, Any], modes: Sequence[str] = ("SEM",),
                        support_min: Optional[Dict[str, int]] = None, episode_tags: Optional[Mapping[str, Mapping[str, Any]]] = None) -> List[dict]:
    for rows in rows_by_scorer.values():
        if any(r.get("namespace") != NAMESPACE for r in rows):
            raise PermissionError("comparator rows must carry the COMPARATOR namespace")
    return evaluate_candidate(rows_by_scorer, fold_map, modes=modes, support_min=support_min, episode_tags=episode_tags)


def comparator_table(metric_rows: Sequence[dict], *, selected: Optional[Sequence[Tuple[str, str]]] = None,
                     required_replicates: Optional[Mapping[str, Sequence[int]]] = None) -> Dict[str, Any]:
    """Development metrics per (method variant, numeric configuration, raw scorer, mode) with the full configuration
    identity (review F05): method_id / method_variant / numeric_config_id / raw_scorer_id / calibration_policy /
    flow_extension / selected_for_seed_expansion / replicate_ids / fit_stages / eligibility / split_scope. ``rows`` is
    the long table (every configuration); ``main_rows`` keeps the selected configuration of each family only when its
    required seed set is complete, plus the no-fit document comparators. Never used for candidate selection."""
    agg = aggregate_replicates(metric_rows)
    stages_by_key: Dict[tuple, set] = defaultdict(set)
    for r in metric_rows:
        stages_by_key[(r["candidate_id"], str(r.get("numeric_portfolio_id")), r["scorer_id"], r["scoring_mode"])].add(r.get("stage"))
    sel = {(str(a), str(b)) for a, b in (selected or [])}
    table = []
    for r in agg:
        e = eligible(r)
        j = J(r["tpr"]) if all(r["tpr"].get(f) is not None for f in FAMILIES) else None
        ident = method_identity(r["candidate_id"], r["scorer_id"], r["scoring_mode"])
        stages = sorted(s for s in stages_by_key[(r["candidate_id"], str(r["numeric_portfolio_id"]), r["scorer_id"], r["scoring_mode"])] if s)
        fit_kind = "NO_FIT" if (ident["method_variant"] == "NON_NEURAL" or not stages) else "TRAINED"
        req = None if (required_replicates is None or fit_kind == "NO_FIT") else sorted(int(x) for x in required_replicates.get(ident["method_id"], ()))
        complete = None if req is None else (sorted(r["replicate_ids"]) == req)
        is_sel = (ident["method_id"], str(r["numeric_portfolio_id"])) in sel
        table.append({**ident, "numeric_config_id": str(r["numeric_portfolio_id"]), "scorer_id": r["scorer_id"], "scoring_mode": r["scoring_mode"], "J": j, "tpr": r["tpr"],
                      "tpr_defined": r["tpr_defined"], "macro_ap": r["macro_ap"], "clean_role_macro_fpr": r["clean_role_macro_fpr"],
                      "coverage_overall": r["coverage_overall"], "technical_conditions_met": e["eligible"], "technical_reasons": e["reasons"],
                      "n_replicates": r["n_replicates"], "replicate_ids": list(r["replicate_ids"]), "replicates_expected": req, "seed_set_complete": complete,
                      "fit_kind": fit_kind, "fit_stages": stages, "selected_for_seed_expansion": is_sel,
                      "technically_excluded_replicates": r.get("technically_excluded_replicates") or [],
                      "clean_fpr_high_consensus": r.get("clean_fpr_high_consensus"), "clean_fpr_low_consensus": r.get("clean_fpr_low_consensus"),
                      "clean_fpr_high_consensus_final_cp": r.get("clean_fpr_high_consensus_final_cp"), "clean_fpr_low_consensus_final_cp": r.get("clean_fpr_low_consensus_final_cp"),
                      "split_scope": "D_DEV_SELECTION_SET_EXPLORATORY", "namespace": NAMESPACE})
    main = [t for t in table if t["fit_kind"] == "NO_FIT" or (t["selected_for_seed_expansion"] and t["seed_set_complete"])]
    return {"schema": "mhguard-p8j1-comparator-table-v2", "binding_status": BINDING_STATUS, "families": list(FAMILIES), "rows": table, "main_rows": main,
            "reading": "rows = every configuration (long table); main_rows = the selected configuration per family with its complete seed set + no-fit comparators; "
                       "every neural method keeps its native primary line (NATIVE_PRIMARY) beside its extensions; all numbers are D_dev selection-set results"}
