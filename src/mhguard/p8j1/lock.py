"""experiment.lock.yaml builder: one flattened record of everything immutable before fit 1. The lock stays
``DRAFT_UNRATIFIED`` until the user-ratified numeric portfolios (and comparator exact bindings) are bound;
nothing is backfilled from legacy YAML."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional

from . import seeds as SD
from .cells import ANCHORS, MIX_WEIGHTS, WEAK_NEGATIVE_CONFIDENCE, WEAK_NEGATIVE_RECIPES
from .schedule import BUDGET
from .selector import ELIGIBILITY, FAMILIES, TIE_TOLERANCE_J

ABLATIONS = ("R1_TO_R0", "SET_TO_MEAN", "MIX_TO_GAUSS", "PAIR_REMOVED_RENORMALIZED", "RANKING_TERM_REMOVED",
             "GEOMETRY_TERM_REMOVED", "OUTGOING_READOUT_REMOVED", "GATE_TO_CONCAT")
SCORERS = ("KNN5", "KNN10", "KNN20", "CENTROID_UNIT_MEAN", "SPHERICAL_PROTOTYPE_2", "SPHERICAL_PROTOTYPE_3", "SPHERICAL_PROTOTYPE_4",
           "DIAGONAL_MAHALANOBIS", "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE")


def build_lock(*, registry: Dict, schedule: Dict, fold_map: Dict, split_path: Path, encoder_spec: Dict, encoder_spec_hash: str,
               role_vocabulary: list, numeric_portfolios: Optional[Dict], comparator_bindings: Optional[Dict],
               dataset_ids: Dict[str, str], monitor_tasks: list, fit_tasks: list, calibration_policy: Dict) -> Dict[str, Any]:
    unresolved = []
    if numeric_portfolios is None:
        unresolved.append("numeric_portfolios_12_per_architecture_and_BASE_start_values_UNRATIFIED")
    if comparator_bindings is None:
        unresolved.append("comparator_exact_models_projections_numeric_configurations_seeds_and_calibration_UNBOUND")
    for k, v in dataset_ids.items():
        if v.startswith("LATE_BIND"):
            unresolved.append(f"dataset_id_unbound:{k}")
    lock = {"schema": "mhguard-p8j1-experiment-lock-v1", "status": "DRAFT_UNRATIFIED" if unresolved else "READY_FOR_VALIDATION",
            "unresolved": unresolved, "namespace": "P8J1",
            "dataset": dict(dataset_ids, split_membership_file=str(split_path), split_membership_sha256=hashlib.sha256(split_path.read_bytes()).hexdigest()),
            "encoder": dict(encoder_spec, spec_hash=encoder_spec_hash), "role_vocabulary": list(role_vocabulary),
            "candidate_registry": {"digest": registry["registry_digest"], "cell_count": registry["cell_count"], "implementation_digest": registry["implementation_digest"],
                                   "test_digest": registry["test_digest"], "anchors_for_execution_order_only": list(ANCHORS)},
            "core_schedule": {"digest": schedule["schedule_digest"], "n_fits": schedule["n_fits"]},
            "numeric_portfolios": numeric_portfolios or {"status": "UNRATIFIED_NOT_BACKFILLED"},
            "d_dev_calibration_oof": {"digest": fold_map["digest"], "task_to_fold": fold_map["task_to_fold"]},
            "objective": {"J": "0.75*mean(T_1..T_4) + 0.25*min(T_1..T_4)", "families": list(FAMILIES), "eligibility": ELIGIBILITY,
                          "tie_tolerance_J": TIE_TOLERANCE_J, "tie_order": ["FOUR_FAMILY_MACRO_AP", "SEED_DISPERSION", "LATENCY", "CANONICAL_CANDIDATE_ID"],
                          "retention": "TOP4_J_THEN_PER_FAMILY_TPR_THEN_FILL_TO_8", "finalists": 6, "no_eligible": "NO_ELIGIBLE_CONFIG"},
            "budgets": BUDGET, "seed_policy": {"master_seed": SD.MASTER_SEED, "rule": SD.RULE_VERSION, "stages": list(SD.STAGES),
                                               "replicates": list(SD.REPLICATES), "deployment_replicate": SD.DEPLOYMENT_REPLICATE},
            "fit_partition": {"candidate_fit_tasks": sorted(fit_tasks), "monitor_tasks": sorted(monitor_tasks), "monitor_source": "D_DEV_CLEAN_ALL_120_UNITS_USER_20260914",
                              "full_refit_tasks": 60, "epoch_rule": "EPISODE_PASS_ONE_RANDOM_SCORABLE_CHECKPOINT_USER_20260914",
                              "monitor_rule": "FIXED_SYNTHETIC_MONITOR_ON_D_DEV_CLEAN_EVERY_5_EPOCHS_PATIENCE_LOWEST_MONITOR_LOSS_CHECKPOINT",
                              "limitation_recorded": "D_dev clean also drives early stopping; the OOF D_dev clean FPR is therefore measured on episodes that shaped the stopping epoch"},
            "corruption": {"MIX": MIX_WEIGHTS, "weak_negative_recipes": list(WEAK_NEGATIVE_RECIPES), "weak_negative_confidence_rank_term_only": WEAK_NEGATIVE_CONFIDENCE,
                           "synthetic_positive": "SENDER_OF_ACTUALLY_CHANGED_SOURCE_OR_ARC_ONLY"},
            "scorers": list(SCORERS), "scoring_modes": ["SEM", "DUAL"], "flow": {"DUAL_branch": "MULTI_EVIDENCE_FLOW_V1", "ablation": "FLOW_S0=SESSION_DIRECTION_FLOW_V1"},
            "calibration_policy_template": calibration_policy, "matched_retraining_ablations": list(ABLATIONS),
            "comparator_bindings": comparator_bindings or {"status": "UNBOUND"},
            "implementation_choices_recorded": {"gate_logit": "Linear(4h,4) over concatenated masked views", "projector": "Linear(z,z)",
                                                 "context_group_source_fraction": 0.5, "group_strength": "0.5*alpha"}}
    lock["lock_digest"] = hashlib.sha256(json.dumps({k: v for k, v in lock.items() if k != "lock_digest"}, sort_keys=True, default=str).encode()).hexdigest()
    return lock


def dump_yaml(lock: Dict[str, Any]) -> str:
    try:
        import yaml
        return yaml.safe_dump(json.loads(json.dumps(lock, default=str)), sort_keys=True, allow_unicode=True)
    except ImportError:
        return json.dumps(lock, indent=1, sort_keys=True, default=str)
