"""Core schedule (192 fits), D_dev calibration-OOF fold map, and fit-budget arithmetic.

Numeric portfolios are NOT generated here: their values live in the user-ratified
``numeric_portfolios.json`` (absent from the repository); schedule rows carry the placeholder id
``NUMERIC_PORTFOLIO_UNRATIFIED`` until the lock binds them.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Sequence

from . import seeds as SD
from .cells import ANCHORS

BUDGET = {"P8_1_CORE": 96 * 2, "P8_2_NUMERIC": 8 * 12 * 2, "P8_3_SEED": 6 * 3, "P8_4_REFIT": 6 * 5,
          "mh_search_maximum": 432, "matched_ablation_maximum": 40, "neural_baseline_maximum": 90, "total_neural_fit_maximum": 562}
NUMERIC_PLACEHOLDER = "NUMERIC_PORTFOLIO_UNRATIFIED"
# User decision 2026-09-14: with validation and dev merged (search already trains on all 60 D_fit tasks) the P8.4 full refit
# duplicates P8.3; the five P8.2 (r0, r1) + P8.3 (r2, r3, r4) replicates of each finalist are final. BUDGET keeps the ratified
# ceilings; the executed MH maximum is 192 + 192 + 18 = 402 (total <= 532 with 40 ablations + 90 baselines).
SUPERSEDED_STAGES = {"P8_4_REFIT": "SUPERSEDED_2026_09_14_P8_3_FIVE_SEED_ROWS_ARE_FINAL"}
MH_SEARCH_EXECUTED_MAXIMUM = BUDGET["P8_1_CORE"] + BUDGET["P8_2_NUMERIC"] + BUDGET["P8_3_SEED"]
NEURAL_BASELINE_EXECUTED_MAXIMUM = 5 * (4 * 3 + 2)      # user 2026-09-14: search 12 + selected-config seed expansion 2 per family (fixed-epoch refit superseded)
TOTAL_EXECUTED_MAXIMUM = MH_SEARCH_EXECUTED_MAXIMUM + BUDGET["matched_ablation_maximum"] + NEURAL_BASELINE_EXECUTED_MAXIMUM   # 402 + 40 + 70 = 512


def budget_arithmetic_ok() -> bool:
    return (BUDGET["P8_1_CORE"] + BUDGET["P8_2_NUMERIC"] + BUDGET["P8_3_SEED"] + BUDGET["P8_4_REFIT"] == BUDGET["mh_search_maximum"]
            and BUDGET["mh_search_maximum"] + BUDGET["matched_ablation_maximum"] + BUDGET["neural_baseline_maximum"] == BUDGET["total_neural_fit_maximum"])


def core_schedule(registry: Dict[str, Any], master_seed: int = SD.MASTER_SEED) -> Dict[str, Any]:
    rows = []
    for c in registry["candidates"]:                       # anchors first (registry execution order)
        for rep in SD.CORE_AND_NUMERIC_REPLICATES:
            rows.append({"fit_id": f"{c['candidate_id']}|P8_1_CORE|r{rep}", "stage": "P8_1_CORE", "candidate_id": c["candidate_id"],
                         "architecture_id": c["architecture_id"], "replicate_id": rep, "numeric_portfolio_id": NUMERIC_PLACEHOLDER,
                         "numeric": "BASE_START_VALUES_UNRATIFIED", "budget_line": "MH_SEARCH",
                         "seeds": SD.seed_bundle("MH", "P8_1_CORE", c["candidate_id"], rep, master_seed=master_seed),
                         "anchor": c["candidate_id"] in ANCHORS, "execution_order": len(rows)})
    if len(rows) != BUDGET["P8_1_CORE"]:
        raise ValueError("core schedule must have 192 fits")
    sched = {"schema": "mhguard-p8j1-core-schedule-v1", "stage": "P8_1_CORE", "fits": rows, "n_fits": len(rows),
             "registry_digest": registry["registry_digest"], "master_seed": master_seed, "seed_rule": SD.RULE_VERSION}
    sched["schedule_digest"] = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    return sched


PRODUCTION_FOLD_PURPOSE = "P8_DDEV_CALIBRATION_OOF"
FIXED_POOL_PURPOSE = "P12_DTEST_FIXED_POOL_SINGLE_FOLD_V1"


def fixed_pool_fold_map(evaluation_tasks: Sequence[int], calibration_tasks: Sequence[int], purpose: str = FIXED_POOL_PURPOSE) -> Dict[str, Any]:
    """Single-fold map of the D_test protocol (PREREG_DTEST_20261020 §3): every evaluated task is held out at once; the conformal
    calibration comes from the CLEAN rows of the fixed pool (tasks <= 80, disjoint from the evaluated tasks), which the evaluator receives
    as ``calibration_only`` rows.  ``task_to_fold`` names the evaluated tasks only, so a calibration row can never be decided."""
    ev = sorted(int(t) for t in evaluation_tasks); cal = sorted(int(t) for t in calibration_tasks)
    if set(ev) & set(cal):
        raise ValueError("evaluation and calibration tasks overlap")
    if not purpose.startswith(("P12_", "ENGINEERING")):
        raise ValueError("a fixed-pool fold map must declare a P12_ or ENGINEERING purpose")
    m = {"schema": "mhguard-p12-fixed-pool-fold-map-v1", "purpose": purpose, "folds": 1, "tasks_per_fold": len(ev), "seed": None, "seed_rule": "NONE_SINGLE_FOLD",
         "task_to_fold": {str(t): 0 for t in ev}, "fold_to_tasks": {"0": ev}, "calibration_only_task_ids": cal,
         "provisional_calibration_source": f"FIXED_POOL_{len(cal)}_TASKS_CLEAN_ONLY", "every_task_evaluated_once": True, "encoder_weights_retrained_per_fold": False}
    m["digest"] = hashlib.sha256(json.dumps({"task_to_fold": m["task_to_fold"], "calibration_only_task_ids": cal}, sort_keys=True).encode()).hexdigest()
    return m


def oof_fold_map(d_dev_tasks: Sequence[int], master_seed: int = SD.MASTER_SEED, folds: int = 5, tasks_per_fold: int = 3,
                 purpose: str = PRODUCTION_FOLD_PURPOSE) -> Dict[str, Any]:
    """Seed-derived deterministic task -> fold map: 15 D_dev tasks into 5 folds of 3, fixed before any score.
    Any other geometry is ENGINEERING only and must be declared through ``purpose`` (recorded in the map)."""
    tasks = sorted(int(t) for t in d_dev_tasks)
    if purpose == PRODUCTION_FOLD_PURPOSE and (folds, tasks_per_fold) != (5, 3):
        raise ValueError("the production D_dev fold map is exactly 5 folds x 3 tasks")
    if purpose != PRODUCTION_FOLD_PURPOSE and not purpose.startswith("ENGINEERING"):
        raise ValueError("a non-production fold map must declare an ENGINEERING purpose")
    if len(tasks) != folds * tasks_per_fold:
        raise ValueError(f"expected {folds * tasks_per_fold} tasks, got {len(tasks)}")
    import random
    seed = SD.derive_seed(master_seed, "EVALUATOR", purpose, "ALL_CANDIDATES", 0, None, "fold_assignment")
    order = list(tasks)
    random.Random(seed).shuffle(order)
    task_to_fold = {t: k % folds for k, t in enumerate(order)}
    fold_to_tasks = {f: sorted(t for t, ff in task_to_fold.items() if ff == f) for f in range(folds)}
    m = {"schema": "mhguard-p8j1-ddev-oof-fold-map-v1", "purpose": purpose, "folds": folds, "tasks_per_fold": tasks_per_fold, "seed": seed, "seed_rule": SD.RULE_VERSION,
         "task_to_fold": {str(t): f for t, f in sorted(task_to_fold.items())}, "fold_to_tasks": {str(f): v for f, v in fold_to_tasks.items()},
         "provisional_calibration_source": f"OTHER_{(folds - 1) * tasks_per_fold}_TASKS_CLEAN_ONLY", "every_task_evaluated_once": True,
         "encoder_weights_retrained_per_fold": False}
    m["digest"] = hashlib.sha256(json.dumps(m["task_to_fold"], sort_keys=True).encode()).hexdigest()
    return m
