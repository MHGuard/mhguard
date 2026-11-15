"""Role-normalized conformal p-values and the Bonferroni union score
(Stage B3, S9).

Reuses ``mhguard.conformal.hierarchical_conformal_pvalues`` directly for the
per-branch backoff-ladder calibration (rather than re-deriving the ladder
logic): it already implements "first key with >= min_cal clean scores wins,
otherwise the guaranteed global rung", fails closed if a global calibration
pool is too small, and returns the chosen key + calibration count per node --
exactly what this module needs to record. ``conformal_pvalue`` (the
single-rung primitive ``hierarchical_conformal_pvalues`` is built on) is used
directly by the exact-numbers unit tests, not re-implemented here.

Semantic and flow are calibrated SEPARATELY (two independent
``CalibrationPools``, each fold-refused against reuse of an out-of-split
row), each with its OWN backoff ladder:

* semantic: role -> role_family -> global.
* flow: (source_role, omega) -> (source_role_family, omega) -> omega -> global.

``role_family`` is optional per role manifest entry (``role_manifest.py``);
when it is ``None`` for a given row that rung is simply SKIPPED in the
path -- the path always still terminates in the global key (never omitted
outright), matching ``hierarchical_conformal_pvalues``'s fail-closed
requirement that every path end in ``global_key``.

Bonferroni union: ``B_i`` = the branches actually AVAILABLE for agent-
checkpoint ``i`` (semantic, flow ONLY -- a third branch is structurally
impossible here and asserted against). ``K_i = |B_i|``,
``p_joint = min(1, K_i * min_b p_i^b)``, ``S_i = 1 - p_joint``, deployment
flag ``S_i >= 1 - alpha``. If flow is unavailable: ``K_i = 1``,
``p_joint = p_sem`` exactly (no multiplier). If semantic is unavailable too:
the agent-checkpoint is ``NOT_SCORABLE`` -- typed, no ``S`` field at all.

Temporal drift and criticality never appear in this module, by construction:
no function here reads or returns anything named ``s_drift`` or
``criticality`` (see the Layer A/B field-lock note in ``schema_v3.py`` for
why those names are reserved to later stages, plumbed through
``pipeline_build.py``, not this one).
"""
from __future__ import annotations

import dataclasses
import hashlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from mhguard.conformal import conformal_pvalue, hierarchical_conformal_pvalues

from ._phase2_serialize_bridge import canonical_json
from .relation_arms import FoldViolation

CONFORMAL_SCORING_SCHEMA_VERSION = "mhguard-conformal-scoring-v1"

GLOBAL_KEY = "__global__"

BRANCH_SEMANTIC = "semantic"
BRANCH_FLOW = "flow"
MAX_BRANCHES = 2  # semantic, flow ONLY -- never a third.

STATUS_SCORABLE = "SCORABLE"
STATUS_NOT_SCORABLE = "NOT_SCORABLE"


def _pair_key(task_instance_id: str, run_id: str) -> str:
    return f"{task_instance_id}|{run_id}"


def _assert_in_split(row: Mapping[str, Any], assignments: Mapping[str, str],
                     allowed_split: str, who: str) -> None:
    task_instance_id = row["task_instance_id"]
    run_id = row["run_id"]
    pair_key = _pair_key(task_instance_id, run_id)
    assigned = assignments.get(pair_key)
    if assigned != allowed_split:
        raise FoldViolation(
            f"{who}: row for (task_instance_id={task_instance_id!r}, "
            f"run_id={run_id!r}) is assigned to split {assigned!r}, not "
            f"{allowed_split!r}; refusing to use any row outside the "
            "allowed split")


def semantic_backoff_path(role_id: str,
                          role_family_or_none: Optional[str]) -> Tuple[str, ...]:
    """role -> role_family (if present) -> global."""
    path = [f"role:{role_id}"]
    if role_family_or_none is not None:
        path.append(f"role_family:{role_family_or_none}")
    path.append(GLOBAL_KEY)
    return tuple(path)


def flow_backoff_path(source_role: str, role_family_or_none: Optional[str],
                      omega: str) -> Tuple[str, ...]:
    """(source_role, omega) -> (source_role_family, omega) -> omega -> global."""
    path = [f"role_omega:{source_role}|{omega}"]
    if role_family_or_none is not None:
        path.append(f"role_family_omega:{role_family_or_none}|{omega}")
    path.append(f"omega:{omega}")
    path.append(GLOBAL_KEY)
    return tuple(path)


@dataclasses.dataclass(frozen=True)
class CalibrationPools:
    schema_version: str
    branch: str
    split_name: str
    split_hash: str
    scores_by_key: Mapping[str, Tuple[float, ...]]
    task_run_pairs_by_key: Mapping[str, Tuple[Tuple[str, str], ...]]
    reference_hash: str
    pool_hash: str


def _build_pools(branch: str, keyed_rows: List[Tuple[Tuple[str, ...], str, str, float]],
                 split_manifest: Mapping[str, Any], allowed_split: str,
                 reference_hash: str) -> CalibrationPools:
    """``keyed_rows``: list of (backoff_path, task_instance_id, run_id, score).
    Every key on every row's path is credited (a row calibrates every rung
    it could ever be backed off to, exactly like a normal calibration set)."""
    scores: Dict[str, list] = {}
    pairs: Dict[str, set] = {}
    for path, task_instance_id, run_id, score in keyed_rows:
        for key in path:
            scores.setdefault(key, []).append(score)
            pairs.setdefault(key, set()).add((task_instance_id, run_id))

    scores_by_key = {k: tuple(v) for k, v in scores.items()}
    task_run_pairs_by_key = {
        k: tuple(sorted(v)) for k, v in pairs.items()
    }
    pool_body = {
        "schema_version": CONFORMAL_SCORING_SCHEMA_VERSION,
        "branch": branch,
        "split_name": allowed_split,
        "split_hash": split_manifest.get("split_hash", ""),
        "scores_by_key": scores_by_key,
    }
    pool_hash = hashlib.sha256(canonical_json(pool_body).encode("utf-8")).hexdigest()

    return CalibrationPools(
        schema_version=CONFORMAL_SCORING_SCHEMA_VERSION,
        branch=branch,
        split_name=allowed_split,
        split_hash=split_manifest.get("split_hash", ""),
        scores_by_key=scores_by_key,
        task_run_pairs_by_key=task_run_pairs_by_key,
        reference_hash=reference_hash,
        pool_hash=pool_hash,
    )


def build_semantic_calibration_pools(
    rows: Sequence[Mapping[str, Any]],
    split_manifest: Mapping[str, Any],
    reference_hash: str,
    allowed_split: str = "D_calibration",
) -> CalibrationPools:
    """``rows``: each ``{"task_instance_id", "run_id", "role_id",
    "role_family", "s_sem"}`` -- one clean calibration semantic score."""
    assignments = split_manifest.get("assignments", {})
    keyed_rows = []
    for row in rows:
        _assert_in_split(row, assignments, allowed_split,
                         "build_semantic_calibration_pools")
        path = semantic_backoff_path(row["role_id"], row.get("role_family"))
        keyed_rows.append(
            (path, row["task_instance_id"], row["run_id"], float(row["s_sem"])))
    return _build_pools(BRANCH_SEMANTIC, keyed_rows, split_manifest,
                        allowed_split, reference_hash)


def build_flow_calibration_pools(
    rows: Sequence[Mapping[str, Any]],
    split_manifest: Mapping[str, Any],
    reference_hash: str,
    allowed_split: str = "D_calibration",
) -> CalibrationPools:
    """``rows``: each ``{"task_instance_id", "run_id", "source_role_id",
    "role_family", "omega", "s_flow"}`` -- one clean calibration flow
    score."""
    assignments = split_manifest.get("assignments", {})
    keyed_rows = []
    for row in rows:
        _assert_in_split(row, assignments, allowed_split,
                         "build_flow_calibration_pools")
        path = flow_backoff_path(
            row["source_role_id"], row.get("role_family"), row["omega"])
        keyed_rows.append(
            (path, row["task_instance_id"], row["run_id"], float(row["s_flow"])))
    return _build_pools(BRANCH_FLOW, keyed_rows, split_manifest,
                        allowed_split, reference_hash)


def _score_one_branch(score: float, path: Tuple[str, ...],
                      pools: CalibrationPools, min_cal: int,
                      min_global_cal: int) -> Dict[str, Any]:
    calibration_by_key = {key: pools.scores_by_key.get(key, ()) for key in path}
    p_arr, used = hierarchical_conformal_pvalues(
        [score], [path], calibration_by_key,
        min_cal=min_cal, min_global_cal=min_global_cal, global_key=GLOBAL_KEY)
    chosen_key, n_cal = used[0]
    n_task_run_support = len(pools.task_run_pairs_by_key.get(chosen_key, ()))
    return {
        "conformal_p_value": float(p_arr[0]),
        "rung": chosen_key,
        "n_cal": int(n_cal),
        "n_task_run_support": n_task_run_support,
        "reference_hash": pools.reference_hash,
    }


def score_semantic_conformal(s_sem: float, role_id: str,
                             role_family_or_none: Optional[str],
                             pools: CalibrationPools, min_cal: int,
                             min_global_cal: int) -> Dict[str, Any]:
    path = semantic_backoff_path(role_id, role_family_or_none)
    return _score_one_branch(s_sem, path, pools, min_cal, min_global_cal)


def score_flow_conformal(s_flow: float, source_role: str,
                         role_family_or_none: Optional[str], omega: str,
                         pools: CalibrationPools, min_cal: int,
                         min_global_cal: int) -> Dict[str, Any]:
    path = flow_backoff_path(source_role, role_family_or_none, omega)
    return _score_one_branch(s_flow, path, pools, min_cal, min_global_cal)


def score_agent_checkpoint(
    semantic_raw: Mapping[str, Any],
    flow_raw: Mapping[str, Any],
    role_id: str,
    role_family_or_none: Optional[str],
    source_role_id: str,
    omega: str,
    semantic_pools: CalibrationPools,
    flow_pools: CalibrationPools,
    min_cal: int,
    min_global_cal: int,
    alpha: float,
) -> Dict[str, Any]:
    """Bonferroni union over the SEMANTIC and FLOW branches ONLY.

    ``semantic_raw`` / ``flow_raw`` are the typed outputs of
    ``references.semantic_score`` / ``references.flow_score``. Returns a
    fully typed row (see module docstring for the exact fusion rule);
    ``NOT_SCORABLE`` carries no ``S`` field at all.
    """
    semantic_out: Dict[str, Any] = {"status": semantic_raw["status"]}
    flow_out: Dict[str, Any] = {"status": flow_raw["status"]}
    branch_p: List[float] = []

    if semantic_raw["status"] == "SEMANTIC_AVAILABLE":
        result = score_semantic_conformal(
            semantic_raw["s_sem"], role_id, role_family_or_none,
            semantic_pools, min_cal, min_global_cal)
        semantic_out.update({"s_sem": float(semantic_raw["s_sem"]), **result})
        branch_p.append(result["conformal_p_value"])

    if flow_raw["status"] == "AVAILABLE":
        result = score_flow_conformal(
            flow_raw["s_flow"], source_role_id, role_family_or_none, omega,
            flow_pools, min_cal, min_global_cal)
        flow_out.update({"s_flow": float(flow_raw["s_flow"]), **result})
        branch_p.append(result["conformal_p_value"])

    assert len(branch_p) <= MAX_BRANCHES, (
        "Bonferroni union forbids more than the semantic and flow branches")

    K = len(branch_p)
    if K == 0:
        return {
            "status": STATUS_NOT_SCORABLE,
            "semantic": semantic_out,
            "flow": flow_out,
        }

    p_joint = min(1.0, K * min(branch_p))
    S = 1.0 - p_joint
    flagged = bool(S >= (1.0 - alpha))
    return {
        "status": STATUS_SCORABLE,
        "semantic": semantic_out,
        "flow": flow_out,
        "K": K,
        "p_joint": p_joint,
        "S": S,
        "flagged": flagged,
    }


__all__ = [
    "CONFORMAL_SCORING_SCHEMA_VERSION", "GLOBAL_KEY", "BRANCH_SEMANTIC",
    "BRANCH_FLOW", "MAX_BRANCHES", "STATUS_SCORABLE", "STATUS_NOT_SCORABLE",
    "semantic_backoff_path", "flow_backoff_path", "CalibrationPools",
    "build_semantic_calibration_pools", "build_flow_calibration_pools",
    "score_semantic_conformal", "score_flow_conformal",
    "score_agent_checkpoint", "conformal_pvalue",
    "hierarchical_conformal_pvalues",
]
