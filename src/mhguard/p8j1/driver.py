# Paper map (MH-Guard): Algorithm 1 -- training loop, reference rows for the role patterns, early stopping; Appendix D hyperparameters.
"""One P8J1 fit (review A5/A6/A8/B5).

* Immutable ``JOB_SPEC.json`` with a training identity digest is written before anything else; a later request into the
  same directory with a different identity is REFUSED (never overwritten, never reused). A COMPLETED record is reused
  only after its artifacts re-hash to the recorded digests.
* Record lifecycle: STARTED (full spec) -> RUNNING -> COMPLETED | TECHNICAL_BLOCKED; attempts are appended durably.
* Epoch = one shuffled pass over the optimizer episodes, one random scorable checkpoint per visit (user decision
  2026-09-14); batches without a contributing anchor are skipped and counted; an epoch whose skipped share exceeds
  MAX_SKIP_FRACTION blocks the fit with INSUFFICIENT_CONTRIBUTING_BATCHES (no silent shorter epoch, no batch shrink on OOM).
* Optimizer / scheduler / clipping follow the numeric file (default: native G/Blind settings — Adam, cosine T_max 10
  eta_min 1e-5 stepped per epoch, no gradient clipping; the finite-gradient check stays).
* Non-finite loss, gradient or parameters block immediately. State/best are written temp+fsync+rename and carry every
  RNG (CPU torch, CUDA, NumPy, Python, sampler/corruption/context generators) and the optimizer.
* Families: MH-Guard cells and the two MLP baselines train with the P8J1 objective; native BlindGuard and the role-aware
  Blind extension train with their native corruption and SupCon on per-checkpoint Blind inputs; native G-Safeguard is
  supervised and lives in ``gs_fit`` (refused here).
* Production jobs (purpose != ENGINEERING) must carry parent experiment id, input dataset versions, data identity,
  a RATIFIED numeric source and an approval id; the data admission refuses any unit outside the explicit allowlists.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import random
import socket
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from mhguard.view_v2 import adapters as AD
from mhguard.view_v2.models_v2 import BlindGuardPatchedPort, blind_native_corruption
from mhguard.view_v2.training_smoke import _to_device, set_determinism
from mhguard.view_v2.view_builder import AgentRoundGraphViewV2

from . import corruption as CO
from .cells import MIX_WEIGHTS, CellConfig, cell_from_id
from .stopping import patience_update
from .encoders import encode_view, family_style
from . import batching as BT
from .losses import BatchItem, p8j1_loss
from .model import MHGuardP8J1
from .sampler import EpisodePassSampler, MonitorSet

RUN_RECORD_SCHEMA = "mhguard-p8j1-run-record-v2"
JOB_SPEC_FILE, HEARTBEAT_FILE, REFUSAL_FILE = "JOB_SPEC.json", "HEARTBEAT", "REFUSAL.json"
PURPOSES = ("ENGINEERING", "INTERIM_DFIT_CLEAN", "FULL_SEARCH")
ENGINEERING_BUDGET_LINE = "ENGINEERING_SMOKE"
REFINEMENT_BUDGET_LINE = "REFINEMENT_STUDY"     # user approval 2026-09-20 (refinements 1-5, fit through evaluation): full-length exploratory fits, never counted toward P8, never selection
BG_TRANSFER_BUDGET_LINE = "BG_TRANSFER_STUDY"    # user order 2026-09-22 (run the experiment): MH-Guard trained/evaluated inside the BlindGuard PI-MMLU benchmark; never counted toward P8, never selection
COMPONENT_CUBE_BUDGET_LINE = "COMPONENT_CUBE_STUDY"   # user order 2026-10-04 (encoder x corruption x scorer cube on P8 D_fit/D_dev); never counted toward P8, never selection
ENGINEERING_CAPS = {"ENGINEERING_STUDY": 300, "ENGINEERING_LONG_STUDY": 1200, REFINEMENT_BUDGET_LINE: 6000, BG_TRANSFER_BUDGET_LINE: 6000, COMPONENT_CUBE_BUDGET_LINE: 6000}
NON_COUNTED_ENGINEERING_LINES = ("ENGINEERING_SMOKE", "ENGINEERING_STUDY", "ENGINEERING_LONG_STUDY", REFINEMENT_BUDGET_LINE, BG_TRANSFER_BUDGET_LINE, COMPONENT_CUBE_BUDGET_LINE)
MEASUREMENT_BUDGET_LINE = "MEASUREMENT"          # 12-anchor resource measurement (approved 2026-09-13), never a quota fit
MEASUREMENT_MAX_UPDATES = 64
MAX_TECHNICAL_ATTEMPTS = 2
MAX_SKIP_FRACTION = 0.5                 # an epoch that skips more than half of its batches is blocked, never silently shortened
EPOCH_RULE = "EPISODE_PASS_ONE_RANDOM_SCORABLE_CHECKPOINT"
RETRYABLE_KINDS = ("IO_ERROR", "CUDA_CAPACITY", "WORKER_PREEMPTION")
BLOCK_KINDS = ("NONFINITE_LOSS", "NONFINITE_GRADIENT", "NONFINITE_PARAMETERS", "INSUFFICIENT_CONTRIBUTING_BATCHES")


class JobIdentityMismatch(PermissionError):
    pass


class CompletedArtifactMismatch(RuntimeError):
    pass


class FitAdmissionError(PermissionError):
    pass


class WorkerPreempted(RuntimeError):
    """Raised by the test hook that emulates a worker kill at an epoch boundary (state already saved)."""


@dataclass(frozen=True)
class NumericConfig:
    lr: float
    weight_decay: float
    batch: int
    tau: float
    alpha: float
    patience: int
    epochs_max: int
    updates_per_epoch: Optional[int] = None   # informational; realized as ceil(n_optimizer_episodes / batch) at fit time
    eval_every: int = 5
    h: int = 256
    z: int = 128
    rank: int = 8
    dropout: float = 0.1
    origin: str = "ENGINEERING_PLACEHOLDER_NOT_PORTFOLIO"
    optimizer: str = "Adam"                                   # natives: Adam; MH: AdamW (user 2026-09-14)
    scheduler: str = "COSINE_T_MAX_10_ETA_MIN_1E-5"           # per-epoch schedule; registry in SCHEDULERS
    grad_clip_norm: Optional[float] = None                    # natives do not clip
    warmup_epochs: int = 0                                    # linear warmup multiplier over the first k epochs (0 = none)
    # scientific constants read from numeric_portfolios.json `fixed_by_document` (2026-09-14): the driver consumes the document, not code defaults
    rank_margin: float = 0.15
    rank_weight: float = 8.7
    geometry_weight: float = 67.6
    context_view_dropout: float = 0.1
    role_lambda: Sequence[float] = (0.2, 0.5, 0.8)
    mix_weights: Dict[str, float] = field(default_factory=lambda: dict(MIX_WEIGHTS))   # document value; always recorded explicitly in the run record
    weak_negative_confidence: float = 0.5
    context_group_source_fraction: float = 0.5
    group_strength_times_alpha: float = 1.0
    min_improvement_rel: float = 0.005                        # v5 (user 2026-09-17): patience resets only on >= 0.5 % improvement over the window anchor
    corruption_definition: str = "V3_NEGATIVE_ONLY_SELECTIVE_20260917"   # recipe definition version bound to the document (v6, user 2026-09-17)
    # v6 (user ratification 2026-09-17, record §19-§20): document-bound; the study alternatives (CLASS, ONE_SOURCE, ALL_NONOVERLAPPING, EUCLID) stay selectable for engineering only
    rank_distance: str = "HALF_COS"                           # chord distance (EUCLID) tested in the remedy studies and not adopted
    corrupt_positives: str = "NONE"                           # corrupted targets are negatives only in the SupCon term
    pair_mode: str = "SELECTIVE_RECEIVER_ROLE"                # PAIR = receiver-role-selective same-role distortion
    group_source_fraction: float = 1.0                        # GROUP touches every row of its targets (CONTEXT keeps context_group_source_fraction)
    # Refinement study (user approval 2026-09-20; exploratory, never P8 selection). Defaults reproduce the ratified fits exactly.
    residual_input: str = "NONE"
    sup_weight: float = 1.0
    preserve_weight: float = 0.0
    preserve_scope: str = "SAME_ROLE"
    neg_weight: float = 0.0
    recipe_strength: Optional[Dict[str, float]] = None       # per-recipe magnitude override (corruption.STRENGTH_SEMANTICS), calibrated on D_fit only
    curriculum_start: float = 1.0                            # corruption strength multiplier at epoch 0, linear -> 1.0 at curriculum_epochs
    curriculum_epochs: int = 0
    # Boundary study (user approval 2026-10-08): label-free control of an alpha-type recipe's strength so that the corrupted rows sit at a
    # chosen ratio of the CURRENT encoder's clean threshold (role bank fitted on a fixed clean sample; threshold = clean score quantile).
    # {"recipe": "GAUSS", "target_ratio": 1.1, "every": 5, "n_views": 80, "alpha0": .06, "alpha_min": .01, "alpha_max": .8, "damping": .5, "quantile": .95}
    adaptive_boundary: Optional[Dict[str, Any]] = None


SCHEDULERS = {
    "COSINE_T_MAX_10_ETA_MIN_1E-5": lambda opt: torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-5),          # native G/Blind (periodic up/down)
    "SGDR_T0_10_TMULT_1_ETA_MIN_1E-5": lambda opt: torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=1, eta_min=1e-5),
    "SGDR_T0_10_TMULT_2_ETA_MIN_1E-5": lambda opt: torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2, eta_min=1e-5),
    "COSINE_T_MAX_EPOCHS_MAX_ETA_MIN_1E-5": None,                                                                                   # resolved with epochs_max
    "NONE": None,
}


@torch.no_grad()
def adaptive_boundary_update(model: torch.nn.Module, job: "FitJob", views: Sequence[AgentRoundGraphViewV2], corrupt_kwargs: Dict[str, Any],
                             gen: torch.Generator, device: str) -> Dict[str, Any]:
    """Boundary study (2026-10-08): re-fit the role bank on the clean sample with the current encoder, read the clean quantile threshold,
    corrupt the same views with the controlled recipe at its current alpha, and move alpha so that the median corrupted score sits at
    target_ratio x threshold (alpha_new = alpha (target / ratio)^(damping / 2), the magnitude law being quadratic).  Uses clean rows only."""
    from .scorers import NormalScorer
    ab = dict(job.numeric.adaptive_boundary); recipe = ab.get("recipe", "GAUSS"); st = corrupt_kwargs["strength"]; alpha = float(st[recipe])
    was_training = model.training; model.eval()
    n_bank = int(round(len(views) * float(ab.get("bank_fraction", 2.0 / 3.0)))); bank_views, probe_views = list(views[:n_bank]), list(views[n_bank:])   # out-of-sample: bank on one part, threshold + corrupted scores on the rest
    zs, roles_all = [], []
    for v in bank_views:
        z, sc, roles = encode_view(model, v, family=job.baseline_family, relation=job.cell.relation, device=device)
        for i in range(len(roles)):
            if sc[i]: zs.append(z[i]); roles_all.append(roles[i])
    scorer = NormalScorer("ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE").fit(np.stack(zs), roles_all, 0)
    clean = []
    for v in probe_views:
        z, sc, roles = encode_view(model, v, family=job.baseline_family, relation=job.cell.relation, device=device)
        clean += [scorer.score(z[i], roles[i])[0] for i in range(len(roles)) if sc[i] and roles[i] in scorer.state and scorer.state[roles[i]].get("supported")]
    thr = float(np.quantile(clean, float(ab.get("quantile", 0.95))))
    pool = CO.DonorPool.from_views(list(views)); corr = []
    for v in probe_views:
        vc, rec = CO.corrupt_view(v, recipe, gen, alpha=job.numeric.alpha, donor_pool=pool, **corrupt_kwargs)
        if not rec.effective: continue
        zk, sck, rk = encode_view(model, vc, family=job.baseline_family, relation=job.cell.relation, device=device)
        for i in rec.targets:
            if sck[i] and rk[i] in scorer.state and scorer.state[rk[i]].get("supported"): corr.append(scorer.score(zk[i], rk[i])[0])
    if was_training: model.train()
    if not corr or thr <= 0:
        return {"alpha_before": alpha, "alpha_after": alpha, "clean_threshold": thr, "corrupted_median": None, "ratio": None, "n_corrupted": len(corr), "skipped": True}
    med = float(np.median(corr)); ratio = med / thr; target = float(ab.get("target_ratio", 1.1)); damp = float(ab.get("damping", 0.5))
    alpha_new = float(np.clip(alpha * (target / ratio) ** (0.5 * damp), float(ab.get("alpha_min", 0.01)), float(ab.get("alpha_max", 0.8))))
    st[recipe] = alpha_new
    return {"alpha_before": alpha, "alpha_after": alpha_new, "clean_threshold": thr, "corrupted_median": med, "ratio": ratio, "n_corrupted": len(corr), "n_clean": len(clean), "n_bank_rows": len(zs), "skipped": False}


def curriculum_multiplier(epoch: int, start: float, n_epochs: int) -> float:
    """Corruption strength multiplier: ``start`` at epoch 0, linearly to 1.0 at epoch ``n_epochs`` (1.0 when no curriculum)."""
    if n_epochs <= 0 or start == 1.0:
        return 1.0
    t = min(1.0, max(0.0, epoch / float(n_epochs)))
    return float(start + (1.0 - start) * t)


def make_optimizer(model: torch.nn.Module, n: NumericConfig):
    if n.optimizer == "Adam":
        opt = torch.optim.Adam(model.parameters(), lr=n.lr, weight_decay=n.weight_decay)
    elif n.optimizer == "AdamW":
        opt = torch.optim.AdamW(model.parameters(), lr=n.lr, weight_decay=n.weight_decay)
    else:
        raise ValueError(f"unregistered optimizer {n.optimizer!r}")
    key = n.scheduler or "NONE"
    if key not in SCHEDULERS:
        raise ValueError(f"unregistered scheduler {key!r}; registered: {sorted(SCHEDULERS)}")
    if key == "NONE":
        base = None
    elif key == "COSINE_T_MAX_EPOCHS_MAX_ETA_MIN_1E-5":
        base = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(int(n.epochs_max), 1), eta_min=1e-5)
    else:
        base = SCHEDULERS[key](opt)
    if n.warmup_epochs and n.warmup_epochs > 0:
        warm = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: min(1.0, (e + 1) / float(n.warmup_epochs)))
        sched = warm if base is None else torch.optim.lr_scheduler.ChainedScheduler([warm, base])
    else:
        sched = base
    return opt, sched


@dataclass
class FitJob:
    fit_id: str
    candidate_id: str
    stage: str
    replicate_id: int
    numeric: NumericConfig
    seeds: Dict[str, int]
    fit_tasks: List[int]
    monitor_tasks: List[int]
    group: str = "MH"
    budget_line: str = ENGINEERING_BUDGET_LINE
    device: str = "cpu"
    max_updates: Optional[int] = None            # engineering cap; None = production
    parent_experiment_id: str = "UNBOUND"
    input_dataset_versions: Dict[str, str] = field(default_factory=dict)
    ablation: Optional[str] = None
    baseline_family: Optional[str] = None
    epoch_rule: str = "MONITOR_PATIENCE"
    purpose: str = "ENGINEERING"
    data_identity: Dict[str, Any] = field(default_factory=dict)      # snapshot digest, optimizer/monitor unit digests, split digest
    code_digest: str = "UNBOUND"
    numeric_source: Dict[str, Any] = field(default_factory=dict)     # {"digest", "status", "ratified_by", "path"}
    approval_id: str = "UNBOUND"
    family_params: Dict[str, Any] = field(default_factory=dict)      # native Blind: k_corrupt, strength; role-aware: role_dim

    @property
    def cell(self) -> CellConfig:
        n = self.numeric
        if self.baseline_family is not None:
            from .baselines import ego_only_config
            cfg = replace(ego_only_config(h=n.h, z=n.z, dropout=n.dropout), ablation_of=f"BASELINE:{self.baseline_family}")
        else:
            cfg = cell_from_id(self.candidate_id, h=n.h, z=n.z, rank=n.rank, dropout=n.dropout, rank_margin=n.rank_margin, rank_weight=n.rank_weight,
                               geometry_weight=n.geometry_weight, context_view_dropout=n.context_view_dropout,
                               rank_distance=n.rank_distance, corrupt_positives=n.corrupt_positives,
                               residual_input=n.residual_input, sup_weight=n.sup_weight, preserve_weight=n.preserve_weight, preserve_scope=n.preserve_scope, neg_weight=n.neg_weight,
                               **({"mix_weights": tuple(sorted(dict(n.mix_weights).items()))} if n.mix_weights else {}))
        if self.ablation is not None:
            from .ablations import apply_ablation
            cfg = apply_ablation(cfg, self.ablation)
        return cfg

    @property
    def is_engineering(self) -> bool:
        return self.budget_line in NON_COUNTED_ENGINEERING_LINES and self.purpose == "ENGINEERING"


def build_model(job: "FitJob", dim: int) -> torch.nn.Module:
    n = job.numeric
    fam = job.baseline_family
    if fam is None:
        return MHGuardP8J1(job.cell, dim=dim)
    if fam == "EGO_ONLY_MLP":
        from .baselines import EgoOnlyMLP
        return EgoOnlyMLP(dim=dim, h=n.h, z=n.z, dropout=n.dropout)
    if fam == "TYPED_ARC_MLP":
        from .baselines import TypedArcMLP
        return TypedArcMLP(dim=dim, h=n.h, z=n.z, dropout=n.dropout)
    if fam == "NATIVE_BLINDGUARD":
        return BlindGuardPatchedPort(dim=dim, hidden=n.h, out=n.z)
    if fam == "ROLE_AWARE_BLIND_EXTENSION":
        from .baselines import RoleAwareBlindExtension
        return RoleAwareBlindExtension(dim=dim, out=n.z, role_dim=int(job.family_params.get("role_dim", 16)))
    if fam == "NATIVE_G_SAFEGUARD":
        raise PermissionError("NATIVE_G_SAFEGUARD is supervised: use mhguard.p8j1.gs_fit (typed TruthChannel admission), never this driver")
    raise ValueError(f"baseline family {fam!r} is not registered")


class FitData:
    """Views plus explicit admission lists. When ``optimizer_units``/``monitor_units`` are given, every presented unit must be
    in one of them; the sampler draws only optimizer units and the monitor only monitor units."""

    def __init__(self, views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], task_of_unit: Mapping[str, int],
                 optimizer_units: Optional[Sequence[str]] = None, monitor_units: Optional[Sequence[str]] = None):
        self.views_by_unit = dict(views_by_unit)
        self.task_of_unit = dict(task_of_unit)
        self.optimizer_units = None if optimizer_units is None else sorted(set(optimizer_units))
        self.monitor_units = None if monitor_units is None else sorted(set(monitor_units))
        if self.optimizer_units is not None:
            allowed = set(self.optimizer_units) | set(self.monitor_units or [])
            bad = sorted(set(self.views_by_unit) - allowed)
            if bad:
                raise FitAdmissionError(f"{len(bad)} presented unit(s) are outside the explicit optimizer/monitor allowlists (first: {bad[0]})")

    def optimizer_views(self, fit_tasks: Sequence[int], monitor_tasks: Sequence[int]) -> Dict[str, Sequence[AgentRoundGraphViewV2]]:
        mon = set(int(t) for t in monitor_tasks)
        units = self.optimizer_units if self.optimizer_units is not None else list(self.views_by_unit)
        return {u: self.views_by_unit[u] for u in units if u in self.views_by_unit and self.task_of_unit[u] in set(fit_tasks) and self.task_of_unit[u] not in mon}

    def monitor_views(self, monitor_tasks: Sequence[int]) -> Dict[str, Sequence[AgentRoundGraphViewV2]]:
        mon = set(int(t) for t in monitor_tasks)
        units = self.monitor_units if self.monitor_units is not None else list(self.views_by_unit)
        return {u: self.views_by_unit[u] for u in units if u in self.views_by_unit and self.task_of_unit[u] in mon}

    def identity(self) -> Dict[str, Any]:
        return {"n_units": len(self.views_by_unit), "unit_ids_digest": hashlib.sha256(json.dumps(sorted(self.views_by_unit)).encode()).hexdigest(),
                "optimizer_units_digest": None if self.optimizer_units is None else hashlib.sha256(json.dumps(self.optimizer_units).encode()).hexdigest(),
                "monitor_units_digest": None if self.monitor_units is None else hashlib.sha256(json.dumps(self.monitor_units).encode()).hexdigest()}


# ----------------------------------------------------------------------------------------------- identity / persistence
def job_identity_fields(job: FitJob) -> Dict[str, Any]:
    return {"candidate_id": job.candidate_id, "cell": asdict(job.cell), "numeric": asdict(job.numeric), "seeds": dict(job.seeds), "stage": job.stage,
            "replicate_id": job.replicate_id, "fit_tasks": sorted(int(t) for t in job.fit_tasks), "monitor_tasks": sorted(int(t) for t in job.monitor_tasks),
            "group": job.group, "budget_line": job.budget_line, "max_updates": job.max_updates, "ablation": job.ablation, "baseline_family": job.baseline_family,
            "epoch_rule": job.epoch_rule, "purpose": job.purpose, "data_identity": dict(job.data_identity), "code_digest": job.code_digest,
            "numeric_source": dict(job.numeric_source), "input_dataset_versions": dict(job.input_dataset_versions), "family_params": dict(job.family_params),
            "parent_experiment_id": job.parent_experiment_id}


def job_identity(job: FitJob) -> str:
    return hashlib.sha256(json.dumps(job_identity_fields(job), sort_keys=True, default=str).encode()).hexdigest()


def _sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _write_record(rec_path: Path, record: Dict[str, Any]) -> None:
    _atomic_write_text(rec_path, json.dumps(record, indent=1, default=str))


def _rng_capture(gens: Mapping[str, torch.Generator]) -> Dict[str, Any]:
    st = {"torch_cpu": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate(), "generators": {k: g.get_state() for k, g in gens.items()}}
    if torch.cuda.is_available():
        st["torch_cuda"] = torch.cuda.get_rng_state_all()
    return st


def _rng_restore(st: Mapping[str, Any], gens: Mapping[str, torch.Generator]) -> None:
    torch.set_rng_state(st["torch_cpu"])
    np.random.set_state(st["numpy"])
    random.setstate(st["python"])
    for k, g in gens.items():
        g.set_state(st["generators"][k])
    if "torch_cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["torch_cuda"])


def _heartbeat(out_dir: Path, note: str = "") -> None:
    _atomic_write_text(out_dir / HEARTBEAT_FILE, json.dumps({"pid": os.getpid(), "host": socket.gethostname(), "at": time.time(), "note": note}))


# ----------------------------------------------------------------------------------------------- reference bank
def reference_rows(model: torch.nn.Module, job: FitJob, data: FitData, units: Sequence[str], device: str, max_cp: int = 2) -> List[Dict[str, Any]]:
    """Uncorrupted clean fit episodes, eval mode, earliest and last scorable checkpoint (max 2), any family."""
    model.eval()
    rows = []
    for u in units:
        enc = []
        for v in sorted(data.views_by_unit[u], key=lambda x: x.checkpoint_index):
            z, sc, roles = encode_view(model, v, family=job.baseline_family, relation=job.cell.relation, device=device)
            if sc.any():
                enc.append((v, z, sc, roles))
        chosen = enc[:1] + enc[-1:] if len(enc) > 1 else enc
        for v, z, sc, roles in chosen[:max_cp]:
            for i, a in enumerate(v.actor_ids):
                if sc[i]:
                    rows.append({"unit_id": u, "task_id": int(data.task_of_unit[u]), "checkpoint_index": v.checkpoint_index, "actor_id": a, "role": roles[i], "z": z[i]})
    return rows


def _save_reference(rows: List[Dict[str, Any]], out_dir: Path) -> Dict[str, Any]:
    z = np.stack([r["z"] for r in rows]) if rows else np.zeros((0, 1), dtype=np.float32)
    tmp = out_dir / "semantic_reference.npz.tmp"
    with open(tmp, "wb") as f:
        np.savez(f, z=z.astype(np.float32))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_dir / "semantic_reference.npz")
    meta = [{k: v for k, v in r.items() if k != "z"} for r in rows]
    _atomic_write_text(out_dir / "semantic_reference_manifest.json", json.dumps({"schema": "mhguard-p8j1-semantic-reference-v1", "rows": meta, "n": len(meta)}, indent=1))
    return {"rows": len(meta), "npz_sha256": _sha_file(out_dir / "semantic_reference.npz"), "manifest_sha256": _sha_file(out_dir / "semantic_reference_manifest.json")}


# ----------------------------------------------------------------------------------------------- native Blind batch
def _blind_step(model: torch.nn.Module, family: str, views: Sequence[AgentRoundGraphViewV2], gen: torch.Generator, dev: str, k: int, strength: float,
                tau: float) -> Tuple[torch.Tensor, Dict[str, Any]]:
    total, n_graphs, n_corr = 0.0, 0, 0
    for v in views:
        b = AD.adapt_bg_per_checkpoint_v2(v)
        x = b.x_actor.to(dev)
        xc, idx = blind_native_corruption(x, gen, k=k, strength=strength)
        if family == "NATIVE_BLINDGUARD":
            z = model(xc, BlindGuardPatchedPort.edge_index_from_adjacency(b.adjacency_src_dst).to(dev))
        else:
            z = model.encode(xc, b.adjacency_src_dst.to(dev), v.actor_public_role_index.to(dev))
        total = total + model.loss(z, idx, tau)
        n_graphs += 1
        n_corr += int(idx.sum())
    loss = total / max(n_graphs, 1)
    return loss, {"total": float(loss.detach()), "skip_update": n_graphs == 0, "n_contributing": n_graphs, "n_corrupted_actors": n_corr,
                  "objective": "NATIVE_BLIND_SUPCON_neg_all" if family == "NATIVE_BLINDGUARD" else "ROLE_AWARE_BLIND_SUPCON", "corruption": "BLIND_NATIVE_x_plus_0.8norm_eps"}


def _blind_mix_step(model: torch.nn.Module, family: str, views: Sequence[AgentRoundGraphViewV2], gen: torch.Generator, dev: str, mix_weights: Dict[str, float],
                    alpha: float, corrupt_kwargs: Dict[str, Any], tau: float, multiplier: float = 1.0) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Component cube (user order 2026-10-04): the native Blind encoder and its SupCon (neg_all) loss, but the synthetic positives come from
    MH-Guard's MIX corruption recipes applied to the view (corrupt_view changes source_embedding_raw as well, so the per-checkpoint Blind
    adapter sees them).  Everything else (inputs, loss, optimiser, stopping) is the native path; no-op draws are skipped."""
    total, n_graphs, n_corr, recipes = 0.0, 0, 0, {}
    pool = CO.DonorPool.from_views(list(views))
    for v in views:
        recipe = CO.draw_recipe(mix_weights, gen)
        vc, rec = CO.corrupt_view(v, recipe, gen, alpha=alpha, donor_pool=pool, multiplier=multiplier, **corrupt_kwargs)
        recipes[rec.recipe] = recipes.get(rec.recipe, 0) + 1
        if rec.no_op or not rec.targets:
            continue
        b = AD.adapt_bg_per_checkpoint_v2(vc)
        idx = torch.zeros(len(vc.actor_ids), dtype=torch.long); idx[list(rec.targets)] = 1
        xc = b.x_actor.to(dev)
        if family == "NATIVE_BLINDGUARD":
            z = model(xc, BlindGuardPatchedPort.edge_index_from_adjacency(b.adjacency_src_dst).to(dev))
        else:
            z = model.encode(xc, b.adjacency_src_dst.to(dev), vc.actor_public_role_index.to(dev))
        total = total + model.loss(z, idx.to(dev), tau)
        n_graphs += 1
        n_corr += int(idx.sum())
    loss = total / max(n_graphs, 1)
    return loss, {"total": float(loss.detach()) if n_graphs else 0.0, "skip_update": n_graphs == 0, "n_contributing": n_graphs, "n_corrupted_actors": n_corr,
                  "objective": "NATIVE_BLIND_SUPCON_neg_all" if family == "NATIVE_BLINDGUARD" else "ROLE_AWARE_BLIND_SUPCON", "corruption": "MH_MIX_RECIPES_ON_BLIND_INPUT", "recipes": recipes}


class _BlindMixMonitor:
    """Fixed MIX-corrupted monitor graphs for the Blind encoder (one draw per monitor view, last checkpoint, fixed by the monitor seed)."""

    def __init__(self, family: str, views: Sequence[AgentRoundGraphViewV2], seed: int, mix_weights: Dict[str, float], alpha: float, corrupt_kwargs: Dict[str, Any]):
        gen = torch.Generator().manual_seed(seed)
        self.family, self.items = family, []
        pool = CO.DonorPool.from_views(list(views)) if views else None
        for v in views:
            recipe = CO.draw_recipe(mix_weights, gen)
            vc, rec = CO.corrupt_view(v, recipe, gen, alpha=alpha, donor_pool=pool, **corrupt_kwargs)
            if rec.no_op or not rec.targets:
                continue
            b = AD.adapt_bg_per_checkpoint_v2(vc)
            idx = torch.zeros(len(vc.actor_ids), dtype=torch.long); idx[list(rec.targets)] = 1
            self.items.append((b, vc, b.x_actor, idx))

    @torch.no_grad()
    def loss(self, model: torch.nn.Module, tau: float, dev: str) -> Dict[str, Any]:
        was = model.training
        model.eval()
        tot = 0.0
        for b, v, xc, idx in self.items:
            if self.family == "NATIVE_BLINDGUARD":
                z = model(xc.to(dev), BlindGuardPatchedPort.edge_index_from_adjacency(b.adjacency_src_dst).to(dev))
            else:
                z = model.encode(xc.to(dev), b.adjacency_src_dst.to(dev), v.actor_public_role_index.to(dev))
            tot = tot + float(model.loss(z, idx.to(dev), tau))
        if was:
            model.train()
        return {"monitor_loss": tot / len(self.items) if self.items else None, "n_graphs": len(self.items)}


class _BlindMonitor:
    """Fixed native-corrupted monitor graphs (one corruption draw per monitor view, fixed by the monitor seed)."""

    def __init__(self, family: str, views: Sequence[AgentRoundGraphViewV2], seed: int, k: int, strength: float):
        gen = torch.Generator().manual_seed(seed)
        self.family, self.items = family, []
        for v in views:
            b = AD.adapt_bg_per_checkpoint_v2(v)
            xc, idx = blind_native_corruption(b.x_actor, gen, k=k, strength=strength)
            self.items.append((b, v, xc, idx))

    @torch.no_grad()
    def loss(self, model: torch.nn.Module, tau: float, dev: str) -> Dict[str, Any]:
        was = model.training
        model.eval()
        tot = 0.0
        for b, v, xc, idx in self.items:
            if self.family == "NATIVE_BLINDGUARD":
                z = model(xc.to(dev), BlindGuardPatchedPort.edge_index_from_adjacency(b.adjacency_src_dst).to(dev))
            else:
                z = model.encode(xc.to(dev), b.adjacency_src_dst.to(dev), v.actor_public_role_index.to(dev))
            tot = tot + float(model.loss(z, idx.to(dev), tau))
        if was:
            model.train()
        return {"monitor_loss": tot / len(self.items) if self.items else None, "n_graphs": len(self.items)}


# ----------------------------------------------------------------------------------------------- the fit
def _production_checks(job: FitJob, data: FitData) -> None:
    if job.purpose not in PURPOSES:
        raise FitAdmissionError(f"unknown purpose {job.purpose!r}")
    if job.is_engineering:
        cap = ENGINEERING_CAPS.get(job.budget_line, 100)   # STUDY / LONG_STUDY (2026-09-17) / REFINEMENT_STUDY (2026-09-20): user-authorised, never counted
        if job.max_updates is None or job.max_updates > cap:
            raise FitAdmissionError(f"engineering jobs need max_updates <= {cap}")
        return
    problems = []
    if job.parent_experiment_id == "UNBOUND":
        problems.append("parent_experiment_id UNBOUND")
    if not job.input_dataset_versions:
        problems.append("input_dataset_versions empty")
    if not job.data_identity.get("snapshot_digest"):
        problems.append("data_identity.snapshot_digest missing")
    if job.numeric_source.get("status") != "RATIFIED" or not job.numeric_source.get("digest"):
        problems.append("numeric_source not RATIFIED")
    if job.approval_id == "UNBOUND":
        problems.append("approval_id UNBOUND")
    if job.code_digest == "UNBOUND":
        problems.append("code_digest UNBOUND")
    if data.optimizer_units is None:
        problems.append("data admission lists missing")
    if job.budget_line == MEASUREMENT_BUDGET_LINE:
        if job.max_updates is None or job.max_updates > MEASUREMENT_MAX_UPDATES:
            problems.append(f"measurement runs need max_updates <= {MEASUREMENT_MAX_UPDATES} successful updates")
    elif job.max_updates is not None:
        problems.append("production fits carry no engineering update cap")
    if problems:
        raise FitAdmissionError("production fit refused: " + "; ".join(problems))


def _verify_completed(record: Dict[str, Any], out_dir: Path) -> None:
    sel = record.get("selected_checkpoint_and_model_artifact_uri") or {}
    best = out_dir / "best.pt"
    if not best.is_file() or _sha_file(best) != sel.get("weights_sha256"):
        raise CompletedArtifactMismatch("best.pt missing or its digest differs from the completed record")
    ref = sel.get("reference") or {}
    for name, key in (("semantic_reference.npz", "npz_sha256"), ("semantic_reference_manifest.json", "manifest_sha256")):
        p = out_dir / name
        if ref.get(key) and (not p.is_file() or _sha_file(p) != ref[key]):
            raise CompletedArtifactMismatch(f"{name} missing or its digest differs from the completed record")


def fit_candidate(job: FitJob, data: FitData, out_dir: Path, *, resume: bool = True, _interrupt_after_epoch: Optional[int] = None) -> Dict[str, Any]:
    """``_interrupt_after_epoch`` is a test-only hook (not part of the job identity): after that epoch's state is saved the
    worker raises WorkerPreempted, emulating a kill; a later call with the same job resumes from the saved boundary."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ident = job_identity(job)
    spec_path, rec_path = out_dir / JOB_SPEC_FILE, out_dir / "RUN_RECORD.json"
    spec = {"schema": "mhguard-p8j1-job-spec-v1", "identity": ident, "fields": job_identity_fields(job), "device": job.device, "fit_id": job.fit_id,
            "approval_id": job.approval_id, "created_at": time.time(), "host": socket.gethostname()}
    if spec_path.is_file():
        stored = json.loads(spec_path.read_text(encoding="utf-8"))
        if stored.get("identity") != ident:
            diff = sorted(k for k in spec["fields"] if stored.get("fields", {}).get(k) != spec["fields"][k])
            _atomic_write_text(out_dir / REFUSAL_FILE, json.dumps({"kind": "JOB_IDENTITY_MISMATCH", "differs_in": diff, "requested_fit_id": job.fit_id, "at": time.time()}, indent=1))
            raise JobIdentityMismatch(f"{out_dir.name}: an earlier job with a different training identity owns this directory (differs in {diff}); refusing reuse/overwrite")
    else:
        _atomic_write_text(spec_path, json.dumps(spec, indent=1, default=str))
    _production_checks(job, data)
    record = json.loads(rec_path.read_text(encoding="utf-8")) if rec_path.is_file() else None
    if record is not None:
        st = record["status_and_attempts"]["status"]
        if st == "COMPLETED":
            _verify_completed(record, out_dir)
            return record
        if st == "TECHNICAL_BLOCKED":
            return record
    else:
        record = {"schema": RUN_RECORD_SCHEMA, "run_id": job.fit_id, "job_identity": ident, "parent_experiment_id": job.parent_experiment_id,
                  "method_and_budget_line": {"group": job.group, "budget_line": job.budget_line, "purpose": job.purpose},
                  "stage_and_candidate_id": {"stage": job.stage, "candidate_id": job.candidate_id, "replicate_id": job.replicate_id, "numeric_portfolio_id": job.numeric.origin},
                  "realized_config": {"cell": asdict(job.cell), "numeric": asdict(job.numeric), "fit_tasks": list(job.fit_tasks), "monitor_tasks": list(job.monitor_tasks),
                                      "ablation": job.ablation, "baseline_family": job.baseline_family, "epoch_rule": job.epoch_rule, "max_updates": job.max_updates,
                                      "family_params": dict(job.family_params), "epoch_definition": "FIXED_SUCCESSFUL_UPDATES_PER_EPOCH"},
                  "derived_seed": dict(job.seeds), "code_and_environment_version": {"torch": torch.__version__, "python": platform.python_version(), "code_digest": job.code_digest},
                  "input_dataset_versions": dict(job.input_dataset_versions), "data_identity": dict(job.data_identity, **data.identity()), "numeric_source": dict(job.numeric_source),
                  "approval_id": job.approval_id, "status_and_attempts": {"status": "STARTED", "attempts": [{"kind": "STARTED", "at": time.time(), "host": socket.gethostname(), "pid": os.getpid()}]},
                  "selected_checkpoint_and_model_artifact_uri": None, "objective_metrics_after_legal_evaluation": None}
        _write_record(rec_path, record)
    record["status_and_attempts"]["status"] = "RUNNING"
    _write_record(rec_path, record)
    _heartbeat(out_dir, "RUNNING")

    cfg, n, dev = job.cell, job.numeric, job.device
    style = family_style(job.baseline_family)
    set_determinism(job.seeds["model_initialization"])
    dim = int(next(iter(data.views_by_unit.values()))[0].source_embedding_unit.shape[1])
    model = build_model(job, dim).to(dev)
    opt, sched = make_optimizer(model, n)
    gens = {"corr": torch.Generator().manual_seed(job.seeds["synthetic_corruption"]), "ctx": torch.Generator().manual_seed(job.seeds["synthetic_corruption"] ^ 0x5F5F)}
    opt_views = data.optimizer_views(job.fit_tasks, job.monitor_tasks)
    if not opt_views:
        raise FitAdmissionError("no optimizer unit after admission/task filtering")
    sampler = EpisodePassSampler(opt_views, {u: data.task_of_unit[u] for u in opt_views}, job.fit_tasks, job.monitor_tasks, job.seeds["batching"])
    gens["sampler"] = sampler.gen
    upe = sampler.updates_per_epoch(n.batch)
    record["realized_config"]["epoch_definition"] = EPOCH_RULE
    record["realized_config"]["updates_per_epoch_realized"] = upe
    record["realized_config"]["n_optimizer_episodes"] = len(sampler.units)
    record["realized_config"]["optimizer"] = {"optimizer": n.optimizer, "scheduler": n.scheduler, "grad_clip_norm": n.grad_clip_norm}
    mon_views = data.monitor_views(job.monitor_tasks)
    k_corr, strength = int(job.family_params.get("k_corrupt", 3)), float(job.family_params.get("strength", 0.8))
    corrupt_kwargs = {"fraction": n.context_group_source_fraction, "group_strength": n.group_strength_times_alpha, "lambdas": tuple(float(x) for x in n.role_lambda),
                      "pair_mode": n.pair_mode, "group_fraction": n.group_source_fraction, "strength": (dict(n.recipe_strength) if n.recipe_strength else None)}
    adapt_views, adapt_gen = [], None
    if n.adaptive_boundary:
        ab = dict(n.adaptive_boundary); recipe_ab = ab.get("recipe", "GAUSS")
        if dict(n.mix_weights) != {recipe_ab: 1.0}:
            raise ValueError("adaptive_boundary requires mix_weights == {recipe: 1.0} for the controlled recipe")
        corrupt_kwargs["strength"] = dict(corrupt_kwargs["strength"] or {}); corrupt_kwargs["strength"][recipe_ab] = float(ab.get("alpha0", n.alpha))
        g_ab = torch.Generator().manual_seed(job.seeds["monitor_set"] ^ 0x7A11)
        units_ab = sorted(opt_views); pick = torch.randperm(len(units_ab), generator=g_ab)[: int(ab.get("n_views", 80))].tolist()
        adapt_views = [opt_views[units_ab[i]][-1] for i in pick]; adapt_gen = torch.Generator().manual_seed(job.seeds["monitor_set"] ^ 0x7A12)
        record["realized_config"]["adaptive_boundary"] = {**ab, "n_views_realized": len(adapt_views), "monitor_strength_fixed_at": float(ab.get("alpha0", n.alpha))}
    if style == "MH":
        monitor = MonitorSet.build(cfg, mon_views, {u: data.task_of_unit[u] for u in mon_views}, job.monitor_tasks, job.seeds["monitor_set"], n.alpha, corrupt_kwargs=corrupt_kwargs)
        has_monitor = bool(monitor.items)
    elif job.family_params.get("corruption") == "MH_MIX":
        monitor = _BlindMixMonitor(job.baseline_family, [mon_views[u][-1] for u in sorted(mon_views)], job.seeds["monitor_set"], dict(n.mix_weights), n.alpha, corrupt_kwargs)
        has_monitor = bool(monitor.items)
    else:
        monitor = _BlindMonitor(job.baseline_family, [v for u in sorted(mon_views) for v in mon_views[u]], job.seeds["monitor_set"], k_corr, strength)
        has_monitor = bool(monitor.items)
    state_path, best_path = out_dir / "state.pt", out_dir / "best.pt"
    epoch0, updates, attempts_total, skips_total, best, best_epoch, bad_evals, history = 0, 0, 0, 0, float("inf"), None, 0, []
    anchor = float("inf")                                       # monitor value at the last patience reset (v5 rule)
    all_records: List[CO.CorruptionRecord] = []
    if resume and state_path.is_file():
        st = torch.load(state_path, map_location="cpu", weights_only=False)
        if st.get("job_identity") != ident:
            raise JobIdentityMismatch("state.pt belongs to a different job identity")
        model.load_state_dict(st["model"]); opt.load_state_dict(st["optimizer"])
        if sched is not None and st.get("scheduler") is not None:
            sched.load_state_dict(st["scheduler"])
        _rng_restore(st["rng"], gens)
        epoch0, updates, attempts_total, skips_total = st["epoch"] + 1, st["updates"], st["attempts_total"], st["skips_total"]
        best, best_epoch, bad_evals, history = st["best"], st["best_epoch"], st["bad_evals"], st["history"]
        anchor = st.get("anchor", best)
        if n.adaptive_boundary:
            last = [h for h in history if h.get("adaptive_boundary") and not h["adaptive_boundary"].get("skipped")]
            if last: corrupt_kwargs["strength"][dict(n.adaptive_boundary).get("recipe", "GAUSS")] = float(last[-1]["adaptive_boundary"]["alpha_after"])
        record["status_and_attempts"]["attempts"].append({"kind": "RESUME_FROM_STATE", "epoch": epoch0, "at": time.time(), "discarded_partial_epoch_updates": "NONE_STATE_IS_EPOCH_BOUNDARY"})
        _write_record(rec_path, record)
    t0 = time.time()
    stopped = None

    def block(kind: str, detail: Dict[str, Any]) -> Dict[str, Any]:
        record["status_and_attempts"]["status"] = "TECHNICAL_BLOCKED"
        record["status_and_attempts"]["attempts"].append({"kind": kind, "at": time.time(), "retryable": False, **detail})
        record["fit_summary"] = {"updates": updates, "attempts": attempts_total, "skipped": skips_total, "epochs_run": len(history), "seconds": round(time.time() - t0, 1),
                                 "history": history, "counts_toward_p8_quota": job.budget_line not in NON_COUNTED_ENGINEERING_LINES + (MEASUREMENT_BUDGET_LINE,), "stop_reason": kind}
        _write_record(rec_path, record)
        return record

    for epoch in range(epoch0, n.epochs_max):
        model.train()
        ep_losses, ep_gn, ep_skips, ep_attempts, ep_success, ep_noops = [], [], 0, 0, 0, 0
        ep_recipes: Dict[str, int] = {}
        ep_records: List[CO.CorruptionRecord] = []
        ep_mod_gn: Dict[str, List[float]] = {}
        t_epoch = time.time()
        rep: Dict[str, Any] = {}
        mult = curriculum_multiplier(epoch, n.curriculum_start, n.curriculum_epochs)
        ab_entry = None
        if n.adaptive_boundary and adapt_views and epoch % int(dict(n.adaptive_boundary).get("every", 5)) == 0:
            ab_entry = adaptive_boundary_update(model, job, adapt_views, corrupt_kwargs, adapt_gen, dev)
        for batch in sampler.epoch_batches(n.batch):
            if job.max_updates is not None and updates >= job.max_updates:
                stopped = "ENGINEERING_UPDATE_CAP"
                break
            ep_attempts += 1
            if style == "MH":
                pool = CO.DonorPool.from_views([v for _, v in batch])
                cis, kis, recs = [], [], []
                for _, v in batch:
                    recipe = CO.draw_recipe(cfg.recipe_weights(), gens["corr"])
                    vc, rec = CO.corrupt_view(v, recipe, gens["corr"], alpha=n.alpha, donor_pool=pool, multiplier=mult, **corrupt_kwargs)
                    ep_records.append(rec)
                    ep_recipes[rec.recipe] = ep_recipes.get(rec.recipe, 0) + 1
                    ep_noops += int(rec.no_op)
                    cis.append(AD.adapt_mh_v2(v, cfg.relation)); kis.append(AD.adapt_mh_v2(vc, cfg.relation)); recs.append(rec)
                # batched forward (2026-09-17): one merged graph for the clean copies, one for the corrupted copies; per-graph
                # outputs are sliced back, so the loss and its bookkeeping are unchanged (batching.py, record §21)
                mc, gc, nac, nec = BT.merge_inputs(cis)
                mk, gk, nak, nek = BT.merge_inputs(kis)
                mc, mk = _to_device(mc, dev), _to_device(mk, dev)
                oc = BT.split_output(model(mc, context_dropout_rng=gens["ctx"], graph_index=gc), nac, nec)
                ok = BT.split_output(model(mk, context_dropout_rng=gens["ctx"], graph_index=gk), nak, nek)
                roles_split = torch.split(mc.actor_role_index, nac)
                items = [BatchItem(oc[i], ok[i], recs[i], roles_split[i]) for i in range(len(recs))]
                loss, rep = p8j1_loss(cfg, items, n.tau, weak_confidence=n.weak_negative_confidence)
            elif job.family_params.get("corruption") == "MH_MIX":
                loss, rep = _blind_mix_step(model, job.baseline_family, [v for _, v in batch], gens["corr"], dev, dict(n.mix_weights), n.alpha, corrupt_kwargs, n.tau, multiplier=mult)
                for rk, rv in rep.get("recipes", {}).items():
                    ep_recipes[rk] = ep_recipes.get(rk, 0) + rv
            else:
                loss, rep = _blind_step(model, job.baseline_family, [v for _, v in batch], gens["corr"], dev, k_corr, strength, n.tau)
                ep_recipes["BLIND_NATIVE"] = ep_recipes.get("BLIND_NATIVE", 0) + len(batch)
            if rep["skip_update"]:
                ep_skips += 1
                continue
            if not torch.isfinite(loss):
                return block("NONFINITE_LOSS", {"epoch": epoch, "attempt": ep_attempts})
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), n.grad_clip_norm if n.grad_clip_norm else float("inf"))   # inf = measure only, no clipping
            if not torch.isfinite(gn):
                return block("NONFINITE_GRADIENT", {"epoch": epoch, "attempt": ep_attempts, "grad_norm": float(gn)})
            if job.family_params.get("measure_module_grads"):
                for name, mod in model.named_children():
                    g2 = [float(p.grad.norm()) ** 2 for p in mod.parameters() if p.grad is not None]
                    ep_mod_gn.setdefault(name, []).append(sum(g2) ** 0.5 if g2 else 0.0)
            opt.step()
            updates += 1
            ep_success += 1
            ep_losses.append(float(loss.detach()))
            ep_gn.append(float(gn))
        attempts_total += ep_attempts
        skips_total += ep_skips
        all_records += ep_records
        if stopped == "ENGINEERING_UPDATE_CAP" and ep_success == 0:
            break                                                     # the cap fell on an epoch boundary: no empty epoch record, no extra monitor pass
        if stopped is None and (ep_success == 0 or ep_skips > MAX_SKIP_FRACTION * ep_attempts):
            return block("INSUFFICIENT_CONTRIBUTING_BATCHES", {"epoch": epoch, "successful": ep_success, "attempts": ep_attempts, "skipped": ep_skips,
                                                             "max_skip_fraction": MAX_SKIP_FRACTION, "updates_per_epoch_realized": upe})
        if sched is not None and stopped is None:
            sched.step()
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            return block("NONFINITE_PARAMETERS", {"epoch": epoch})
        entry = {"epoch": epoch, "updates": updates, "successful_this_epoch": ep_success, "attempts": ep_attempts, "skipped": ep_skips, "noop_copies": ep_noops,
                 "lr": float(opt.param_groups[0]["lr"]), "corruption_multiplier": mult,
                 "mean_loss": float(np.mean(ep_losses)) if ep_losses else None, "grad_norm_mean": float(np.mean(ep_gn)) if ep_gn else None,
                 "recipes": dict(sorted(ep_recipes.items())), "effective_change": CO.effective_change_report(ep_records) if ep_records else {},
                 "epoch_seconds": round(time.time() - t_epoch, 3), "n_contributing_last": rep.get("n_contributing"), "adaptive_boundary": ab_entry,
                 "controlled_alpha": (float(corrupt_kwargs["strength"][dict(n.adaptive_boundary).get("recipe", "GAUSS")]) if n.adaptive_boundary else None),
                 "grad_norm_by_module": {k: float(np.mean(v)) for k, v in ep_mod_gn.items()} if ep_mod_gn else None}
        if has_monitor and ((epoch + 1) % n.eval_every == 0 or stopped or epoch + 1 == n.epochs_max):
            mrep = monitor.loss(model, cfg, n.tau, dev) if style == "MH" else monitor.loss(model, n.tau, dev)
            entry["monitor"] = mrep
            ml = mrep.get("monitor_loss")
            best, anchor, bad_evals, ckpt_improved, reset = patience_update(best, anchor, bad_evals, ml, n.min_improvement_rel)
            entry["patience"] = {"anchor": (None if anchor == float("inf") else anchor), "bad_evals": bad_evals, "reset": reset, "min_improvement_rel": n.min_improvement_rel}
            if ckpt_improved:
                best_epoch = epoch
                _atomic_torch_save({"model": model.state_dict(), "epoch": epoch, "monitor_loss": ml, "job_identity": ident}, best_path)
        history.append(entry)
        _atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": (None if sched is None else sched.state_dict()),
                            "rng": _rng_capture(gens), "epoch": epoch, "updates": updates,
                            "attempts_total": attempts_total, "skips_total": skips_total, "best": best, "best_epoch": best_epoch, "bad_evals": bad_evals, "anchor": anchor,
                            "history": history, "job_identity": ident}, state_path)
        _heartbeat(out_dir, f"epoch {epoch}")
        if _interrupt_after_epoch is not None and epoch == _interrupt_after_epoch:
            record["status_and_attempts"]["attempts"].append({"kind": "WORKER_PREEMPTED_TEST_HOOK", "epoch": epoch, "at": time.time()})
            _write_record(rec_path, record)
            raise WorkerPreempted(f"emulated kill after epoch {epoch}")
        if stopped:
            break
        if has_monitor and job.epoch_rule == "MONITOR_PATIENCE" and bad_evals >= n.patience:
            stopped = "PATIENCE"
            break
    if not best_path.is_file():                                   # no monitor evaluation happened (refit rule): keep final weights
        _atomic_torch_save({"model": model.state_dict(), "epoch": history[-1]["epoch"] if history else -1, "monitor_loss": None, "job_identity": ident}, best_path)
        best_epoch = history[-1]["epoch"] if history else -1
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True)["model"])
    ref = _save_reference(reference_rows(model, job, data, sorted(opt_views), dev), out_dir)
    record["status_and_attempts"]["status"] = "COMPLETED"
    record["status_and_attempts"]["attempts"].append({"kind": "COMPLETED", "stop_reason": stopped or "EPOCHS_MAX", "at": time.time()})
    record["selected_checkpoint_and_model_artifact_uri"] = {"best_epoch": best_epoch, "best_monitor_loss": None if best == float("inf") else best,
                                                            "weights": str(best_path), "weights_sha256": _sha_file(best_path), "reference": ref}
    record["fit_summary"] = {"updates": updates, "attempts": attempts_total, "skipped": skips_total, "epochs_run": len(history), "seconds": round(time.time() - t0, 1),
                             "history": history, "counts_toward_p8_quota": job.budget_line not in NON_COUNTED_ENGINEERING_LINES + (MEASUREMENT_BUDGET_LINE,), "stop_reason": stopped or "EPOCHS_MAX",
                             "effective_change": CO.effective_change_report(all_records) if all_records else {}}
    _write_record(rec_path, record)
    _heartbeat(out_dir, "COMPLETED")
    return json.loads(rec_path.read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------------- retry
def classify_failure(exc: BaseException) -> Tuple[str, bool]:
    """(kind, retryable): only I/O, CUDA capacity and worker preemption are retryable; identity/admission/shape/value
    errors are blocked at once. OOM never shrinks the batch; it is retried once with the identical job."""
    if isinstance(exc, (JobIdentityMismatch, CompletedArtifactMismatch, FitAdmissionError)):
        return type(exc).__name__.upper(), False
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return "CUDA_CAPACITY", True
    if isinstance(exc, RuntimeError) and ("CUDA" in str(exc) or "cuda" in str(exc)):
        return "CUDA_CAPACITY", True
    if isinstance(exc, (PermissionError, ValueError, KeyError, TypeError, AssertionError, IndexError)):
        return "NON_RETRYABLE_" + type(exc).__name__.upper(), False
    if isinstance(exc, OSError):
        return "IO_ERROR", True
    if isinstance(exc, (KeyboardInterrupt, WorkerPreempted)):
        return "WORKER_PREEMPTION", True
    return "UNCLASSIFIED_" + type(exc).__name__.upper(), False


def run_with_retry(job: FitJob, data: FitData, out_dir: Path, *, backoff_seconds: Sequence[float] = (30.0,), sleep=time.sleep) -> Dict[str, Any]:
    """Durable attempt cap 2 counted from the record on disk (survives process restarts); one retry, same job, only for
    retryable kinds. Identity mismatches and admission refusals propagate (no record is written for them)."""
    out_dir = Path(out_dir)
    rec_path = out_dir / "RUN_RECORD.json"

    def failures() -> int:
        if not rec_path.is_file():
            return 0
        return sum(1 for a in json.loads(rec_path.read_text(encoding="utf-8"))["status_and_attempts"]["attempts"] if a.get("kind") == "TECHNICAL_FAILURE")

    def append_failure(kind: str, retryable: bool, exc: BaseException) -> None:
        if not rec_path.is_file():
            return
        rec = json.loads(rec_path.read_text(encoding="utf-8"))
        rec["status_and_attempts"]["attempts"].append({"kind": "TECHNICAL_FAILURE", "cause": kind, "error": f"{type(exc).__name__}: {exc}"[:500], "retryable": retryable, "at": time.time()})
        _write_record(rec_path, rec)

    while True:
        try:
            return fit_candidate(job, data, out_dir)
        except (JobIdentityMismatch, CompletedArtifactMismatch, FitAdmissionError):
            raise
        except Exception as exc:  # noqa: BLE001
            kind, retryable = classify_failure(exc)
            append_failure(kind, retryable, exc)
            if not retryable or failures() >= MAX_TECHNICAL_ATTEMPTS:
                if rec_path.is_file():
                    rec = json.loads(rec_path.read_text(encoding="utf-8"))
                    rec["status_and_attempts"]["status"] = "TECHNICAL_BLOCKED"
                    rec["status_and_attempts"]["attempts"].append({"kind": "TECHNICAL_BLOCKED", "cause": kind, "attempts_used": failures(), "at": time.time()})
                    _write_record(rec_path, rec)
                    return rec
                raise
            sleep(backoff_seconds[0])
