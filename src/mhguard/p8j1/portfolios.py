"""numeric_portfolios.json: the user-ratified joint numeric portfolios (P8 §3 P8.2, YAML ``numeric_axes_varied_jointly``).

What the file fixes, before any result is seen:
* ``base``      : the BASE start values used by every P8.1 core fit (96 x 2);
* ``portfolios``: exactly 12 joint numeric combinations, applied to every architecture (an optional per-architecture
                  override may replace the list for a named architecture, still exactly 12);
* ``profiles``  : named width profiles (h, z, dropout); BASE_h256_z128 is fixed by the document;
* ``epoch_definition`` and ``epochs_max``: how long an epoch is and the hard cap (patience stops earlier);
* ``fixed_by_document``: constants that are NOT portfolio axes and must keep their document values.
Axes varied jointly (document): profile, rank, batch, lr, wd, temperature (tau), alpha, patience.
The validator refuses an UNRATIFIED file, any missing/invalid axis, deviations of the fixed constants, and duplicate
portfolios; it warns (not refuses) when the 12 portfolios look like a one-factor-at-a-time grid, which the document
excludes as a procedure. ``resolve`` turns the file into driver NumericConfigs per architecture.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SCHEMA = "mhguard-p8-numeric-portfolios-v1"
N_PORTFOLIOS = 12
AXES = ("profile", "rank", "batch", "lr", "wd", "temperature", "alpha", "patience")
RANKS_ALLOWED = (8, 16)
BASE_PROFILE = "BASE_h256_z128"
EVAL_EVERY_EPOCHS = 5
FIXED_BY_DOCUMENT = {"eval_every_epochs": 5, "rank_margin": 0.15, "rank_weight": 8.7, "geometry_weight": 67.6, "context_view_dropout": 0.1,
                     # v4 (user 2026-09-17): rank/geometry weights from the share rule 0.80/0.15/0.05 on the real 12-anchor measurement (was 0.5/0.1: rank 1.1 %, geometry 0.009 % of the loss)
                     # v3 (user ratification 2026-09-14): mixture share ∝ hypothesis confidence (strong 1.0, weak 0.5); confidence = max-entropy 0.5;
                     # GROUP strength 1.0·alpha (weakness carried by the source fraction and the confidence); rank/geometry weights unchanged until the anchor measurement
                     "role_lambda": [0.2, 0.5, 0.8], "mix_weights": {"GAUSS": 0.25, "ROLE": 0.25, "PAIR": 0.25, "CONTEXT": 0.125, "GROUP": 0.125},
                     "weak_negative_confidence": 0.5,
                     "context_group_source_fraction": 0.5, "group_strength_times_alpha": 1.0,
                     # v5 (user 2026-09-17): early stopping counts only improvements >= 0.5 % over the window anchor (tiny creeping gains no longer extend training to epochs_max)
                     "min_improvement_rel": 0.005,
                     # v6 (user ratification 2026-09-17, record §19-§20): corrupted targets are negatives only (no pseudo-class positives), GROUP touches every row of
                     # its targets, PAIR = receiver-role-selective same-role distortion (the arc-bag swap is invisible to the sender), alpha moved to the portfolio axis (.5)
                     "corrupt_positives": "NONE", "pair_mode": "SELECTIVE_RECEIVER_ROLE", "group_source_fraction": 1.0,
                     "corruption_definition": "V3_NEGATIVE_ONLY_SELECTIVE_20260917",
                     # user decisions 2026-09-14 (contract amendments, not portfolio axes)
                     "monitor_set": "D_DEV_CLEAN_ALL_120_UNITS", "optimizer_fit_tasks": "ALL_60_D_FIT",
                     "epoch_rule": "EPISODE_PASS_ONE_RANDOM_SCORABLE_CHECKPOINT",
                     "optimizer": "AdamW", "scheduler": "COSINE_T_MAX_10_ETA_MIN_1E-5", "grad_clip_norm": None, "warmup_epochs": 0}
SCHEDULERS_ALLOWED = ("COSINE_T_MAX_10_ETA_MIN_1E-5", "SGDR_T0_10_TMULT_1_ETA_MIN_1E-5", "SGDR_T0_10_TMULT_2_ETA_MIN_1E-5", "COSINE_T_MAX_EPOCHS_MAX_ETA_MIN_1E-5", "NONE")
USER_CHOICE_KEYS = ("optimizer", "scheduler", "grad_clip_norm", "warmup_epochs")   # fixed for a revision, chosen by the user (not document constants)
OPTIONAL_FIXED_KEYS = ("context_group_source_fraction", "group_strength_times_alpha", "min_improvement_rel", "corruption_definition",
                       "corrupt_positives", "pair_mode", "group_source_fraction")   # absent in older files: the document default applies (warned)
SCIENTIFIC_CONSTANT_KEYS = ("rank_margin", "rank_weight", "geometry_weight", "context_view_dropout", "role_lambda", "mix_weights", "weak_negative_confidence",
                            "context_group_source_fraction", "group_strength_times_alpha", "min_improvement_rel", "corruption_definition",
                            "corrupt_positives", "pair_mode", "group_source_fraction")   # copied into every NumericConfig so the driver reads the document, not code
EPOCH_RULES = ("EPISODE_PASS",)
SUPERSEDED_EPOCH_RULES = ("ONE_PASS_OVER_FIT_VIEWS", "FIXED_UPDATES_PER_EPOCH")


class PortfolioError(ValueError):
    pass


def template() -> Dict[str, Any]:
    slot = {axis: None for axis in AXES}
    return {
        "schema": SCHEMA,
        "status": "UNRATIFIED",
        "ratified_by": None, "ratified_on": None, "note": None,
        "how_to_fill": {
            "base": "BASE start values for all 192 P8.1 fits: fill every axis; profile must be BASE_h256_z128.",
            "portfolios": "Exactly 12 entries. Each fills all 8 axes. Vary several axes at once (joint portfolios), not one axis per entry.",
            "profiles": "Width presets referenced by the 'profile' axis. BASE_h256_z128 is fixed; add others with their own name, h, z, dropout.",
            "rank": "Role-pair embedding width for R1 cells, 8 or 16 (ignored by R0 cells, still recorded).",
            "batch": "Episodes-views per optimizer step (task -> episode -> checkpoint sampling).",
            "lr / wd": "AdamW learning rate and weight decay.",
            "temperature": "SupCon temperature tau.",
            "alpha": "GAUSS/GROUP corruption strength relative to ||x|| (0 < alpha <= 1).",
            "patience": "Number of consecutive monitor evaluations (every 5 epochs, monitor = the 120 D_dev clean episodes with a fixed synthetic corruption) without improvement before stopping.",
            "fixed_by_document": "Constants that are not portfolio axes: document values (loss weights, MIX, lambda, eval_every) plus the dated user amendments (monitor set, 60 fit tasks, episode-pass epoch, Adam + cosine T_max 10 eta_min 1e-5, no gradient clipping). The validator refuses deviations.",
            "epoch_definition": "EPISODE_PASS (user 2026-09-14): one epoch = one shuffled pass over every optimizer episode, one random scorable checkpoint per visit; updates per epoch = ceil(episodes / batch), derived at fit time. FIXED_UPDATES_PER_EPOCH and ONE_PASS_OVER_FIT_VIEWS are superseded.",
            "epochs_max": "Hard cap on epochs for search fits (patience normally stops earlier); the refit uses the fixed epoch count from the rule.",
            "per_architecture_overrides": "Optional: {architecture_id: [12 portfolios]} when one architecture needs different values. Leave empty otherwise.",
            "finish": "Set status to RATIFIED with ratified_by and ratified_on; then run scripts/p8/validate_numeric_portfolios.py.",
        },
        "profiles": {BASE_PROFILE: {"h": 256, "z": 128, "dropout": None},
                     "PROFILE_SMALL": {"h": None, "z": None, "dropout": None, "note": "optional narrower width; delete if unused"},
                     "PROFILE_LARGE": {"h": None, "z": None, "dropout": None, "note": "optional wider width; delete if unused"}},
        "base": dict(slot, profile=BASE_PROFILE),
        "portfolios": [dict({"portfolio_id": f"NP{k:02d}"}, **slot) for k in range(1, N_PORTFOLIOS + 1)],
        "per_architecture_overrides": {},
        "epoch_definition": {"rule": "EPISODE_PASS", "updates_per_epoch": None, "checkpoint_per_visit": "ONE_RANDOM_SCORABLE"},
        "epochs_max": None,
        "fixed_by_document": dict(FIXED_BY_DOCUMENT),
    }


def _num(v, name: str, lo: float, hi: Optional[float] = None, integer: bool = False, lo_inclusive: bool = True) -> None:
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)):
        raise PortfolioError(f"{name}: missing or not a number ({v!r})")
    if not math.isfinite(v):
        raise PortfolioError(f"{name}: non-finite value")
    if integer and int(v) != v:
        raise PortfolioError(f"{name}: must be an integer ({v!r})")
    if (v < lo if lo_inclusive else v <= lo) or (hi is not None and v > hi):
        raise PortfolioError(f"{name}: {v!r} outside the allowed range")


def _check_entry(e: Dict[str, Any], name: str, profiles: Dict[str, Any]) -> None:
    missing = [a for a in AXES if e.get(a) is None]
    if missing:
        raise PortfolioError(f"{name}: unfilled axes {missing}")
    if e["profile"] not in profiles:
        raise PortfolioError(f"{name}: unknown profile {e['profile']!r}")
    if e["rank"] not in RANKS_ALLOWED:
        raise PortfolioError(f"{name}: rank must be one of {RANKS_ALLOWED}")
    _num(e["batch"], f"{name}.batch", 1, integer=True)
    _num(e["lr"], f"{name}.lr", 0.0, lo_inclusive=False)
    _num(e["wd"], f"{name}.wd", 0.0)
    _num(e["temperature"], f"{name}.temperature", 0.0, lo_inclusive=False)
    _num(e["alpha"], f"{name}.alpha", 0.0, 1.0, lo_inclusive=False)
    _num(e["patience"], f"{name}.patience", 1, integer=True)


def _check_profiles(profiles: Dict[str, Any]) -> None:
    if BASE_PROFILE not in profiles:
        raise PortfolioError(f"profile {BASE_PROFILE} is fixed by the document and must be present")
    for name, p in profiles.items():
        _num(p.get("h"), f"profiles.{name}.h", 1, integer=True)
        _num(p.get("z"), f"profiles.{name}.z", 1, integer=True)
        _num(p.get("dropout"), f"profiles.{name}.dropout", 0.0, 1.0)
    if (profiles[BASE_PROFILE]["h"], profiles[BASE_PROFILE]["z"]) != (256, 128):
        raise PortfolioError(f"{BASE_PROFILE} must be h=256, z=128")


def _axis_signature(e: Dict[str, Any]) -> Tuple:
    return tuple(e[a] for a in AXES)


def validate(doc: Dict[str, Any], architecture_ids: Optional[Sequence[str]] = None, require_ratified: bool = True) -> Dict[str, Any]:
    """Raises PortfolioError on any refusal; returns {"digest", "warnings", "n_portfolios", "architectures_with_overrides"}."""
    if doc.get("schema") != SCHEMA:
        raise PortfolioError("wrong schema")
    if require_ratified and doc.get("status") != "RATIFIED":
        raise PortfolioError("status is not RATIFIED (fill the file, then set status/ratified_by/ratified_on)")
    if doc.get("status") == "RATIFIED" and (not doc.get("ratified_by") or not doc.get("ratified_on")):
        raise PortfolioError("RATIFIED requires ratified_by and ratified_on")
    fx = doc.get("fixed_by_document", {})
    warnings_fixed = []
    for k, v in FIXED_BY_DOCUMENT.items():
        if k in USER_CHOICE_KEYS:
            continue
        if k in OPTIONAL_FIXED_KEYS and k not in fx:
            warnings_fixed.append(f"fixed_by_document.{k} absent (older file): document constant {v!r} applies")
            continue
        if fx.get(k) != v:
            raise PortfolioError(f"fixed_by_document.{k} deviates from the document value {v!r}; it is not a portfolio axis")
    if fx.get("optimizer") not in ("Adam", "AdamW"):
        raise PortfolioError("fixed_by_document.optimizer must be Adam or AdamW")
    if fx.get("scheduler") not in SCHEDULERS_ALLOWED:
        raise PortfolioError(f"fixed_by_document.scheduler must be one of {SCHEDULERS_ALLOWED}")
    if fx.get("grad_clip_norm") is not None:
        _num(fx.get("grad_clip_norm"), "fixed_by_document.grad_clip_norm", 0.0, lo_inclusive=False)
    _num(fx.get("warmup_epochs", 0), "fixed_by_document.warmup_epochs", 0, integer=True)
    profiles = doc.get("profiles") or {}
    _check_profiles(profiles)
    _check_entry(doc.get("base") or {}, "base", profiles)
    if doc["base"]["profile"] != BASE_PROFILE:
        raise PortfolioError("base.profile must be BASE_h256_z128")
    _assert_finite(doc, "doc")
    ed = doc.get("epoch_definition") or {}
    if ed.get("rule") in SUPERSEDED_EPOCH_RULES:
        raise PortfolioError(f"epoch rule {ed['rule']} was superseded by the user decision of 2026-09-14: use EPISODE_PASS (updates_per_epoch is derived, leave it null)")
    if ed.get("rule") not in EPOCH_RULES:
        raise PortfolioError(f"epoch_definition.rule must be one of {EPOCH_RULES}")
    if ed.get("updates_per_epoch") is not None:
        raise PortfolioError("EPISODE_PASS derives updates_per_epoch from the data; leave it null")
    _num(doc.get("epochs_max"), "epochs_max", EVAL_EVERY_EPOCHS, integer=True)
    warnings: List[str] = []

    def check_list(lst: Sequence[Dict[str, Any]], where: str) -> None:
        if len(lst) != N_PORTFOLIOS:
            raise PortfolioError(f"{where}: exactly {N_PORTFOLIOS} portfolios are required, got {len(lst)}")
        ids = [e.get("portfolio_id") for e in lst]
        if len(set(ids)) != N_PORTFOLIOS or any(not i for i in ids):
            raise PortfolioError(f"{where}: portfolio ids must be present and unique")
        for e in lst:
            _check_entry(e, f"{where}.{e['portfolio_id']}", profiles)
        sigs = [_axis_signature(e) for e in lst]
        if len(set(sigs)) != N_PORTFOLIOS:
            raise PortfolioError(f"{where}: two portfolios carry identical values")
        constant = [a for a in AXES if len({e[a] for e in lst}) == 1]
        if constant:
            warnings.append(f"{where}: axes constant across all 12 portfolios: {constant} (joint variation expected)")
        base_sig = _axis_signature(doc["base"])
        one_factor = [e["portfolio_id"] for e, s in zip(lst, sigs) if sum(x != y for x, y in zip(s, base_sig)) == 1]
        if len(one_factor) >= N_PORTFOLIOS // 2:
            warnings.append(f"{where}: {len(one_factor)} portfolios differ from BASE in exactly one axis ({one_factor}); the document excludes a one-factor-at-a-time procedure")
        if any(s == base_sig for s in sigs):
            warnings.append(f"{where}: a portfolio equals BASE (allowed, but it repeats the P8.1 numeric)")

    check_list(doc.get("portfolios") or [], "portfolios")
    overrides = doc.get("per_architecture_overrides") or {}
    for arch, lst in overrides.items():
        if architecture_ids is not None and arch not in set(architecture_ids):
            raise PortfolioError(f"per_architecture_overrides: unknown architecture {arch!r}")
        check_list(lst, f"per_architecture_overrides.{arch}")
    digest = hashlib.sha256(json.dumps({k: doc[k] for k in ("profiles", "base", "portfolios", "per_architecture_overrides", "epoch_definition", "epochs_max", "fixed_by_document")},
                                       sort_keys=True).encode()).hexdigest()
    return {"digest": digest, "warnings": warnings + warnings_fixed, "n_portfolios": N_PORTFOLIOS, "architectures_with_overrides": sorted(overrides), "status": doc.get("status")}


def _numeric(e: Dict[str, Any], doc: Dict[str, Any], n_fit_views: Optional[int], origin: str) -> Dict[str, Any]:
    prof = doc["profiles"][e["profile"]]
    fx = doc["fixed_by_document"]
    consts = {k: fx.get(k, FIXED_BY_DOCUMENT[k]) for k in SCIENTIFIC_CONSTANT_KEYS}
    return {"lr": float(e["lr"]), "weight_decay": float(e["wd"]), "batch": int(e["batch"]), "tau": float(e["temperature"]), "alpha": float(e["alpha"]),
            "patience": int(e["patience"]), "epochs_max": int(doc["epochs_max"]), "updates_per_epoch": None, "eval_every": EVAL_EVERY_EPOCHS,
            "h": int(prof["h"]), "z": int(prof["z"]), "rank": int(e["rank"]), "dropout": float(prof["dropout"]), "origin": origin,
            "optimizer": fx["optimizer"], "scheduler": fx["scheduler"], "grad_clip_norm": fx["grad_clip_norm"], "warmup_epochs": int(fx.get("warmup_epochs", 0)),
            **{k: (dict(v) if isinstance(v, dict) else (list(v) if isinstance(v, list) else v)) for k, v in consts.items()}}


def resolve(doc: Dict[str, Any], architecture_ids: Sequence[str], n_fit_views: Optional[int] = None) -> Dict[str, Any]:
    """Validated file -> {"base": NumericConfig fields, "by_architecture": {arch: [{"portfolio_id", "numeric"}] x 12}, "digest"}."""
    v = validate(doc, architecture_ids)
    base = _numeric(doc["base"], doc, n_fit_views, origin="BASE")
    by_arch = {}
    for arch in architecture_ids:
        lst = (doc.get("per_architecture_overrides") or {}).get(arch) or doc["portfolios"]
        by_arch[arch] = [{"portfolio_id": e["portfolio_id"], "numeric": _numeric(e, doc, n_fit_views, origin=e["portfolio_id"])} for e in lst]
    return {"base": base, "by_architecture": by_arch, "digest": v["digest"], "warnings": v["warnings"], "status": doc["status"], "ratified_by": doc.get("ratified_by"),
            "ratified_on": doc.get("ratified_on")}


def _refuse_constant(name: str):
    raise PortfolioError(f"non-finite JSON constant {name!r} is refused")


def _assert_finite(x, where: str) -> None:
    if isinstance(x, bool):
        return
    if isinstance(x, float) and not math.isfinite(x):
        raise PortfolioError(f"{where}: non-finite number")
    if isinstance(x, dict):
        for k, v in x.items():
            _assert_finite(v, f"{where}.{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            _assert_finite(v, f"{where}[{i}]")


def load(path: Path) -> Dict[str, Any]:
    """Strict JSON: NaN/Infinity constants are refused at parse time."""
    return json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=_refuse_constant)


def ratify(doc: Dict[str, Any], *, by: str, on: str, note: Optional[str] = None) -> Dict[str, Any]:
    """Stamp a validated draft as RATIFIED without touching any numeric value (the approval record is the user's message)."""
    d = json.loads(json.dumps(doc))
    validate(d, require_ratified=False)
    d["status"], d["ratified_by"], d["ratified_on"] = "RATIFIED", by, on
    if note:
        d["note"] = note
    validate(d)
    return d


# ---------------------------------------------------------------------------------------- comparator numeric configurations
BASELINE_SCHEMA = "mhguard-p8-baseline-numeric-v1"
BASELINE_AXES = {
    "NATIVE_BLINDGUARD": ("lr", "wd", "batch", "temperature", "k_corrupt", "strength", "hidden", "out", "patience"),
    "NATIVE_G_SAFEGUARD": ("lr", "wd", "batch", "dropout", "hidden", "heads", "layers", "patience"),
    "EGO_ONLY_MLP": ("h", "z", "dropout", "batch", "lr", "wd", "temperature", "alpha", "patience"),
    "TYPED_ARC_MLP": ("h", "z", "dropout", "batch", "lr", "wd", "temperature", "alpha", "patience"),
    "ROLE_AWARE_BLIND_EXTENSION": ("lr", "wd", "batch", "temperature", "k_corrupt", "strength", "out", "role_dim", "patience"),
}
BASELINE_CONFIGS_PER_FAMILY = 4


def baseline_template() -> Dict[str, Any]:
    return {"schema": BASELINE_SCHEMA, "status": "UNRATIFIED", "ratified_by": None, "ratified_on": None,
            "how_to_fill": "Four numeric configurations per family (each fills every axis listed for that family); MH portfolios live in numeric_portfolios.json, never here. "
                           "Row policy for every comparator: scored at EVERY checkpoint like MH-Guard (user 2026-09-13). Epoch = episode pass, monitor = D_dev clean, "
                           "optimizer Adam + cosine T_max 10 (user 2026-09-14) for every family.",
            "row_policy": "EVERY_CHECKPOINT", "epoch_rule": "EPISODE_PASS", "optimizer": "Adam", "scheduler": "COSINE_T_MAX_10_ETA_MIN_1E-5", "grad_clip_norm": None, "epochs_max": None,
            "families": {fam: {"axes": list(axes), "configs": [dict({"config_id": f"{fam}:C{k:02d}"}, **{a: None for a in axes}) for k in range(1, BASELINE_CONFIGS_PER_FAMILY + 1)]}
                         for fam, axes in BASELINE_AXES.items()}}


# Axes that change the effective operator or objective of each comparator (review F07, verified 2026-09-14 on the pinned
# patched GATSCL: type-0 ``encode`` uses fc(3D -> out) and ``neg_all`` uses fc1(out -> out); the GAT layer sized by
# ``hidden`` receives no gradient, so ``hidden`` is INACTIVE for NATIVE_BLINDGUARD and for the role-aware extension).
INACTIVE_AXES = {"NATIVE_BLINDGUARD": ("hidden",), "ROLE_AWARE_BLIND_EXTENSION": ("hidden",), "NATIVE_G_SAFEGUARD": (), "EGO_ONLY_MLP": (), "TYPED_ARC_MLP": ()}


def ineffective_configs(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Configurations that differ from the family's first configuration only in inactive axes (a changed config must
    change the effective operator or objective)."""
    out = []
    for fam, block in (doc.get("families") or {}).items():
        cfgs = block.get("configs") or []
        if not cfgs:
            continue
        base = cfgs[0]
        acting = [a for a in block.get("axes", []) if a not in INACTIVE_AXES.get(fam, ())]
        for c in cfgs[1:]:
            changed = [a for a in block.get("axes", []) if c.get(a) != base.get(a)]
            if changed and not any(a in acting for a in changed):
                out.append({"family": fam, "config_id": c.get("config_id"), "changed_axes": changed, "inactive_axes": list(INACTIVE_AXES.get(fam, ())),
                            "reason": "differs from the first configuration only in inactive axes"})
    return out


def validate_baseline(doc: Dict[str, Any], require_ratified: bool = True, require_effective: bool = False) -> Dict[str, Any]:
    if doc.get("schema") != BASELINE_SCHEMA:
        raise PortfolioError("wrong baseline schema")
    if require_ratified and doc.get("status") != "RATIFIED":
        raise PortfolioError("baseline numeric file is not RATIFIED")
    _assert_finite(doc, "doc")
    if doc.get("row_policy") != "EVERY_CHECKPOINT":
        raise PortfolioError("row_policy must be EVERY_CHECKPOINT (user 2026-09-13)")
    if doc.get("epoch_rule") != "EPISODE_PASS" or doc.get("optimizer") not in ("Adam", "AdamW") or doc.get("scheduler") not in SCHEDULERS_ALLOWED:
        raise PortfolioError("epoch_rule must be EPISODE_PASS, optimizer Adam/AdamW, scheduler registered (user 2026-09-14)")
    _num(doc.get("epochs_max"), "epochs_max", 1, integer=True)
    fams = doc.get("families") or {}
    if set(fams) != set(BASELINE_AXES):
        raise PortfolioError(f"families must be exactly {sorted(BASELINE_AXES)}")
    for fam, block in fams.items():
        cfgs = block.get("configs") or []
        if len(cfgs) != BASELINE_CONFIGS_PER_FAMILY:
            raise PortfolioError(f"{fam}: exactly {BASELINE_CONFIGS_PER_FAMILY} configurations")
        sigs = set()
        for c in cfgs:
            missing = [a for a in BASELINE_AXES[fam] if c.get(a) is None]
            if missing or not c.get("config_id"):
                raise PortfolioError(f"{fam}: unfilled axes {missing} in {c.get('config_id')}")
            sigs.add(tuple(c[a] for a in BASELINE_AXES[fam]))
        if len(sigs) != BASELINE_CONFIGS_PER_FAMILY:
            raise PortfolioError(f"{fam}: duplicate configurations")
    ineff = ineffective_configs(doc)
    if require_effective and ineff:
        raise PortfolioError(f"ineffective comparator configurations (review F07): {ineff}")
    return {"digest": hashlib.sha256(json.dumps({"families": fams, "epochs_max": doc["epochs_max"], "row_policy": doc["row_policy"]}, sort_keys=True).encode()).hexdigest(),
            "status": doc.get("status"), "ineffective_configs": ineff}
