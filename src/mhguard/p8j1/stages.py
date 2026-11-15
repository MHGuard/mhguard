"""Stage schedules after P8.1 (P8 operating document §3): P8.2 joint numeric (8 architectures x 12 portfolios x 2
replicates = 192), P8.3 seed expansion (6 finalists x replicates 2-4 = 18), P8.4 full refit (6 x 5 = 30), matched
retraining ablations (8 x 5 = 40 on the selected combination) and the neural baseline plan (5 families x (4 x 3 + 5) = 85).

Numeric portfolios and baseline numeric configurations are USER-RATIFIED inputs. Until they exist the rows carry typed
placeholders and ``materialize`` (orchestrate.py) refuses to turn them into jobs — except under the explicit engineering
smoke rule, which forces ``budget_line = ENGINEERING_SMOKE`` and the update cap.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Sequence

from . import seeds as SD
from .ablations import ABLATIONS
from .baselines import NEURAL_BASELINE_FAMILIES, BaselineFamilyPlan, baseline_plan
from .schedule import BUDGET

NUMERIC_UNRATIFIED = "NUMERIC_PORTFOLIO_UNRATIFIED"
BASELINE_NUMERIC_UNBOUND = "BASELINE_NUMERIC_UNBOUND"
PORTFOLIOS_PER_ARCHITECTURE = 12
REFIT_EPOCH_RULE = "FULL_REFIT_EPOCHS_EQUAL_MAX_BEST_EPOCH_OVER_THE_CANDIDATE_REPLICATES_PLUS_ONE"   # user 2026-09-13 (MH P8.4 superseded 2026-09-14; rule kept for the comparator refit)
ABLATION_SEED_RULE = "PARENT_P8_2_R0_R1_AND_P8_3_R2_R3_R4_SEED_BUNDLE_PER_REPLICATE"                    # user 2026-09-13/14: ablation k reuses the parent's own bundle k


class SupersededStageError(RuntimeError):
    pass


def parent_seed_bundle(candidate_id: str, numeric_portfolio_id: str, rep: int) -> Dict[str, int]:
    """The finalist's own bundle for replicate k: P8.2 for r0/r1, P8.3 for r2..r4 (the P8.4 refit no longer exists)."""
    stage = "P8_2_NUMERIC" if rep in SD.CORE_AND_NUMERIC_REPLICATES else "P8_3_SEED"
    return SD.seed_bundle("MH", stage, f"{candidate_id}|{numeric_portfolio_id}", rep)


class UnratifiedNumericError(RuntimeError):
    pass


def _finish(rows: List[dict], stage: str, extra: Dict[str, Any]) -> Dict[str, Any]:
    ids = [r["fit_id"] for r in rows]
    if len(set(ids)) != len(ids):
        dup = sorted({x for x in ids if ids.count(x) > 1})
        raise ValueError(f"{stage}: duplicate fit ids {dup[:3]}")
    for i, r in enumerate(rows):
        r["execution_order"] = i
    out = {"schema": f"mhguard-p8j1-stage-schedule-v1", "stage": stage, "fits": rows, "n_fits": len(rows), "master_seed": SD.MASTER_SEED,
           "seed_rule": SD.RULE_VERSION, **extra}
    out["schedule_digest"] = hashlib.sha256(json.dumps(rows, sort_keys=True, default=str).encode()).hexdigest()
    return out


def _portfolio_rows(arch: str, portfolios: Optional[Sequence[dict]]) -> List[dict]:
    if portfolios is None:
        return [{"portfolio_id": f"{NUMERIC_UNRATIFIED}:{k:02d}", "numeric": None} for k in range(PORTFOLIOS_PER_ARCHITECTURE)]
    if len(portfolios) != PORTFOLIOS_PER_ARCHITECTURE:
        raise ValueError(f"{arch}: exactly {PORTFOLIOS_PER_ARCHITECTURE} ratified portfolios are required, got {len(portfolios)}")
    return [{"portfolio_id": str(p["portfolio_id"]), "numeric": dict(p["numeric"])} for p in portfolios]


def numeric_schedule(retained_architecture_ids: Sequence[str], portfolios_by_architecture: Optional[Dict[str, Sequence[dict]]]) -> Dict[str, Any]:
    if len(retained_architecture_ids) > 8:
        raise ValueError("at most eight retained architectures enter P8.2")
    rows = []
    for arch in retained_architecture_ids:
        for p in _portfolio_rows(arch, None if portfolios_by_architecture is None else portfolios_by_architecture[arch]):
            for rep in SD.CORE_AND_NUMERIC_REPLICATES:
                rows.append({"fit_id": f"{arch}|P8_2_NUMERIC|{p['portfolio_id']}|r{rep}", "stage": "P8_2_NUMERIC", "candidate_id": arch,
                             "architecture_id": arch, "replicate_id": rep, "numeric_portfolio_id": p["portfolio_id"], "numeric": p["numeric"],
                             "budget_line": "MH_SEARCH", "seeds": SD.seed_bundle("MH", "P8_2_NUMERIC", f"{arch}|{p['portfolio_id']}", rep)})
    if len(rows) > BUDGET["P8_2_NUMERIC"]:
        raise ValueError("P8.2 exceeds its 192-fit budget")
    return _finish(rows, "P8_2_NUMERIC", {"portfolios_ratified": portfolios_by_architecture is not None, "retained": list(retained_architecture_ids)})


def _finalist_rows(finalists: Sequence[dict], stage: str, replicates: Sequence[int], budget_key: str, **row_extra) -> List[dict]:
    if len(finalists) > 6:
        raise ValueError("at most six finalists")
    rows = []
    for f in finalists:
        for rep in replicates:
            rows.append({"fit_id": f"{f['candidate_id']}|{stage}|{f['numeric_portfolio_id']}|r{rep}", "stage": stage, "candidate_id": f["candidate_id"],
                         "architecture_id": f["candidate_id"], "replicate_id": rep, "numeric_portfolio_id": f["numeric_portfolio_id"],
                         "numeric": (None if f.get("numeric") is None else dict(f["numeric"])), "budget_line": "MH_SEARCH",
                         "seeds": SD.seed_bundle("MH", stage, f"{f['candidate_id']}|{f['numeric_portfolio_id']}", rep), **row_extra})
    if len(rows) > BUDGET[budget_key]:
        raise ValueError(f"{stage} exceeds its budget")
    return rows


def seed_schedule(finalists: Sequence[dict]) -> Dict[str, Any]:
    """finalists: [{candidate_id, numeric_portfolio_id, numeric}] from the P8.2 six-finalist rule."""
    return _finish(_finalist_rows(finalists, "P8_3_SEED", SD.SEED_EXPANSION_REPLICATES, "P8_3_SEED"), "P8_3_SEED", {})


def refit_schedule(finalists: Sequence[dict], epochs_by_finalist: Dict[str, int], full_fit_tasks: Sequence[int]) -> Dict[str, Any]:
    from .schedule import SUPERSEDED_STAGES
    raise SupersededStageError(f"P8_4_REFIT: {SUPERSEDED_STAGES['P8_4_REFIT']} (P8.2 r0/r1 + P8.3 r2..r4 of each finalist are the final replicates)")
    """Full refit on all 60 D_fit tasks, no monitor split; epochs fixed per finalist = max best epoch over its replicates + 1
    (compute with orchestrate.refit_epochs)."""
    rows = []
    for f in finalists:
        key = f"{f['candidate_id']}|{f['numeric_portfolio_id']}"
        if key not in epochs_by_finalist:
            raise KeyError(f"refit epochs must be keyed by (architecture, portfolio): missing {key}")
        e = int(epochs_by_finalist[key])
        if e < 1:
            raise ValueError("refit epochs must be >= 1")
        rows += _finalist_rows([f], "P8_4_REFIT", SD.REPLICATES, "P8_4_REFIT", epochs_fixed=e, epoch_rule=REFIT_EPOCH_RULE,
                               fit_tasks=sorted(int(t) for t in full_fit_tasks), monitor_tasks=[])
    if len(rows) > BUDGET["P8_4_REFIT"]:
        raise ValueError("P8.4 exceeds its 30-fit budget")
    return _finish(rows, "P8_4_REFIT", {"epoch_rule": REFIT_EPOCH_RULE, "n_full_fit_tasks": len(set(full_fit_tasks))})


def ablation_schedule(winner: dict, ablations: Sequence[str] = ABLATIONS, replicates: Sequence[int] = SD.REPLICATES) -> Dict[str, Any]:
    if any(a not in ABLATIONS for a in ablations):
        raise ValueError("unregistered ablation")
    from .ablations import applicable
    from .cells import cell_from_id
    parent_cfg = cell_from_id(winner["candidate_id"])
    not_applicable = {}
    kept = []
    for a in ablations:
        ok, why = applicable(parent_cfg, a)
        (kept.append(a) if ok else not_applicable.__setitem__(a, why))
    rows = []
    for a in kept:
        for rep in replicates:
            rows.append({"fit_id": f"{winner['candidate_id']}|ABLATION|{a}|{winner['numeric_portfolio_id']}|r{rep}", "stage": "ABLATION",
                         "candidate_id": winner["candidate_id"], "architecture_id": winner["candidate_id"], "replicate_id": rep,
                         "numeric_portfolio_id": winner["numeric_portfolio_id"], "numeric": (None if winner.get("numeric") is None else dict(winner["numeric"])),
                         "ablation": a, "paired_group_id": f"{winner['candidate_id']}|{winner['numeric_portfolio_id']}", "budget_line": "MATCHED_ABLATION",
                         "seeds": parent_seed_bundle(winner["candidate_id"], winner["numeric_portfolio_id"], rep)})   # parent's own bundle k
    if len(rows) > BUDGET["matched_ablation_maximum"]:
        raise ValueError("ablations exceed the 40-fit budget")
    return _finish(rows, "ABLATION", {"parent": {"candidate_id": winner["candidate_id"], "numeric_portfolio_id": winner["numeric_portfolio_id"], "stage": "P8_2_NUMERIC+P8_3_SEED"},
                                      "not_applicable": not_applicable, "applicable": kept,
                                      "applicability_rule": "REVIEW_F09_2026_09_14: an ablation is scheduled only when the parent has the component; absent components are NOT_APPLICABLE, never identity controls read as contributions",
                                      "same_seeds_as_parent": True, "seed_rule": ABLATION_SEED_RULE,
                                      "seed_note": "each ablation replicate k reuses the parent's own seed bundle k: P8.2 for r0/r1, P8.3 for r2..r4 (paired 1:1 by seed)"})


BASELINE_DRIVER_FAMILIES = ("NATIVE_BLINDGUARD", "EGO_ONLY_MLP", "TYPED_ARC_MLP", "ROLE_AWARE_BLIND_EXTENSION")   # clean-only; G is supervised (gs_fit)
_COMMON = ("lr", "wd", "batch", "temperature", "alpha", "patience", "h", "z", "dropout")


def baseline_numeric_to_driver(family: str, config: Dict[str, Any], *, epochs_max: int, optimizer: str = "Adam", scheduler: str = "COSINE_T_MAX_10_ETA_MIN_1E-5",
                               grad_clip_norm: Optional[float] = None, warmup_epochs: int = 0) -> Dict[str, Any]:
    """Map a ratified comparator configuration onto the driver NumericConfig + family_params; axes the family ignores are
    recorded in ``effective_config`` so the numerical identity states what actually acted (review B5)."""
    c = dict(config)
    fam_params, ignored = {}, []
    if family == "NATIVE_BLINDGUARD":
        num = {"lr": c["lr"], "weight_decay": c["wd"], "batch": int(c.get("batch", 8)), "tau": c["temperature"], "alpha": 0.0, "patience": int(c["patience"]),
               "h": int(c["hidden"]), "z": int(c["out"]), "rank": 8, "dropout": 0.0}
        fam_params = {"k_corrupt": int(c["k_corrupt"]), "strength": float(c["strength"])}
        ignored = ["alpha", "rank", "dropout"]
    elif family == "ROLE_AWARE_BLIND_EXTENSION":
        num = {"lr": c["lr"], "weight_decay": c["wd"], "batch": int(c.get("batch", 8)), "tau": c["temperature"], "alpha": 0.0, "patience": int(c["patience"]),
               "h": int(c.get("hidden", 256)), "z": int(c["out"]), "rank": 8, "dropout": 0.0}
        fam_params = {"k_corrupt": int(c["k_corrupt"]), "strength": float(c["strength"]), "role_dim": int(c["role_dim"])}
        ignored = ["alpha", "rank", "dropout", "h"]
    elif family == "NATIVE_G_SAFEGUARD":
        num = {"lr": c["lr"], "weight_decay": c["wd"], "batch": int(c["batch"]), "tau": 0.0, "alpha": 0.0, "patience": int(c["patience"]),
               "h": int(c["hidden"]), "z": 1, "rank": 8, "dropout": float(c["dropout"])}
        fam_params = {"hidden": int(c["hidden"]), "heads": int(c["heads"]), "layers": int(c["layers"]), "dropout": float(c["dropout"])}
        ignored = ["tau", "alpha", "rank", "z"]
    elif family in ("EGO_ONLY_MLP", "TYPED_ARC_MLP"):
        num = {"lr": c["lr"], "weight_decay": c["wd"], "batch": int(c["batch"]), "tau": c["temperature"], "alpha": c["alpha"], "patience": int(c["patience"]),
               "h": int(c["h"]), "z": int(c["z"]), "rank": 8, "dropout": float(c["dropout"])}
        ignored = ["rank"]
    else:
        raise ValueError(f"{family}: unregistered comparator family")
    num.update({"epochs_max": int(epochs_max), "updates_per_epoch": None, "eval_every": 5, "origin": str(c["config_id"]), "optimizer": optimizer, "scheduler": scheduler,
                "grad_clip_norm": grad_clip_norm, "warmup_epochs": int(warmup_epochs)})
    return {"numeric": num, "family_params": fam_params, "effective_config": {"acting_axes": [k for k in num if k not in ignored], "ignored_axes": ignored}}


def baseline_schedule(families: Sequence[str] = NEURAL_BASELINE_FAMILIES, numeric_by_family: Optional[Dict[str, Sequence[dict]]] = None) -> Dict[str, Any]:
    """Configuration search per family: 4 numeric configurations x 3 seeds (r0..r2) = 12; 60 for the five families.
    ``numeric_by_family[fam]`` = [{"config_id", "numeric": driver numeric dict, "family_params"?}] (from baseline_numeric_to_driver).
    The selected configuration is then expanded by two seeds (``baseline_seed_expansion_schedule``); the fixed-epoch
    five-seed full refit was superseded by the user on 2026-09-14 (same redundancy as the MH P8.4 refit)."""
    plans = baseline_plan()
    rows = []
    for fam in families:
        plan: BaselineFamilyPlan = plans[fam]
        cfgs = ([{"config_id": f"{BASELINE_NUMERIC_UNBOUND}:{k:02d}", "numeric": None, "family_params": {}} for k in range(plan.numeric_configurations)]
                if numeric_by_family is None else [{"config_id": str(c["config_id"]), "numeric": dict(c["numeric"]), "family_params": dict(c.get("family_params") or {})}
                                                  for c in numeric_by_family[fam]])
        if len(cfgs) != plan.numeric_configurations:
            raise ValueError(f"{fam}: {plan.numeric_configurations} numeric configurations required")
        for c in cfgs:
            for rep in range(plan.seeds_per_configuration):
                rows.append({"fit_id": f"{fam}|BASELINE|{c['config_id']}|r{rep}", "stage": "BASELINE", "candidate_id": fam, "architecture_id": fam,
                             "replicate_id": rep, "numeric_portfolio_id": c["config_id"], "numeric": c["numeric"], "family_params": c["family_params"], "baseline_family": fam,
                             "budget_line": "NEURAL_BASELINE", "phase": "CONFIGURATION_SEARCH", "seeds": SD.seed_bundle("BASELINE", "BASELINE", f"{fam}|{c['config_id']}", rep)})
    if len(rows) > BUDGET["neural_baseline_maximum"]:
        raise ValueError("baselines exceed the 90-fit budget")
    return _finish(rows, "BASELINE", {"families": list(families), "namespace": "COMPARATOR", "binding_status": plans[families[0]].binding_status})


def baseline_seed_expansion_schedule(selected_by_family: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """User 2026-09-14: the selected configuration of each family gets replicates r3 and r4 under the SAME seed series,
    monitor and early-stopping rule as its search fits, so every comparator ends with five replicates like an MH finalist.
    ``selected_by_family[fam]`` = {"config_id", "numeric", "family_params"?} (from the BASELINE selection)."""
    plans = baseline_plan()
    rows = []
    for fam, sel in selected_by_family.items():
        plan: BaselineFamilyPlan = plans[fam]
        start = plan.seeds_per_configuration
        for rep in range(start, start + plan.selected_seed_expansion):
            rows.append({"fit_id": f"{fam}|BASELINE|{sel['config_id']}|r{rep}", "stage": "BASELINE_SEED", "candidate_id": fam, "architecture_id": fam, "replicate_id": rep,
                         "numeric_portfolio_id": str(sel["config_id"]), "numeric": dict(sel["numeric"]), "family_params": dict(sel.get("family_params") or {}),
                         "baseline_family": fam, "budget_line": "NEURAL_BASELINE", "phase": "SELECTED_SEED_EXPANSION",
                         "seeds": SD.seed_bundle("BASELINE", "BASELINE", f"{fam}|{sel['config_id']}", rep)})
    if len(rows) > BUDGET["neural_baseline_maximum"]:
        raise ValueError("baselines exceed the 90-fit budget")
    return _finish(rows, "BASELINE_SEED", {"families": list(selected_by_family), "namespace": "COMPARATOR", "binding_status": plans[next(iter(selected_by_family))].binding_status,
                                           "rule": "SELECTED_CONFIG_PLUS_TWO_SEEDS_SAME_MONITOR_RULE_NO_FIXED_EPOCH_REFIT"})


def unresolved_numeric(schedule: Dict[str, Any]) -> List[str]:
    return [r["fit_id"] for r in schedule["fits"] if not isinstance(r.get("numeric"), dict)]
