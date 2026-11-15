"""Native G-Safeguard supervised path (review plan §6): the only P8 fit that sees labels.

Admission: units must be D_fit CLEAN or D_fit main-family (TASK_CONDITIONED_TRUTH_EXCLUSION_V1) attack units from the
frozen design; optimizer 55 tasks / monitor 5 tasks; every other condition, D_dev, D_calibration and D_test are refused
at admission. Labels reach the model only through the typed ``TruthChannel`` -> ``gs_adapt_fit`` boundary (strict JSON
booleans, roster/onset/compromised-set cross-checked by LabelDatasetV1); the score path takes no truth and refuses one.
Objective: node-wise BCE with logits over the observable mask (native G loss); optimizer Adam (lr, wd) + cosine T_max 10 eta_min 1e-5 as in
the pinned train.py. Epoch = one shuffled pass over the admitted optimizer episodes, one random checkpoint per visit (same rule as MH, user 2026-09-14).
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from mhguard.view_v2 import adapters as AD
from mhguard.view_v2.models_v2 import GSafeguardPaperPort, TruthChannel, gs_adapt_fit, gs_loss
from mhguard.view_v2.scoring import ScoreRecord, score_gs
from mhguard.view_v2.training_smoke import set_determinism
from mhguard.view_v2.view_builder import AgentRoundGraphViewV2

from .design import MAIN_FAMILY
from .stopping import patience_update
from .driver import JobIdentityMismatch, _atomic_torch_save, _atomic_write_text, _rng_capture, _rng_restore, _sha_file

LABEL_NAME = "direct_compromise_label"
ALLOWED_CONDITIONS = ("CLEAN", MAIN_FAMILY)


class GSAdmissionError(PermissionError):
    pass


@dataclass
class GSJob:
    fit_id: str
    replicate_id: int
    config_id: str
    lr: float
    weight_decay: float
    dropout: float
    hidden: int
    heads: int
    layers: int
    patience: int
    epochs_max: int
    batch_units: int
    seeds: Dict[str, int]
    fit_tasks: List[int]
    monitor_tasks: List[int]
    device: str = "cpu"
    budget_line: str = "NEURAL_BASELINE"
    purpose: str = "ENGINEERING"
    max_updates: Optional[int] = None
    eval_every: int = 5
    parent_experiment_id: str = "UNBOUND"
    label_dataset_digest: str = "UNBOUND"
    family: str = "NATIVE_G_SAFEGUARD"
    grad_clip_norm: Optional[float] = None      # review F06: native train.py clips nothing; None = measure the norm only, never change the gradient
    min_improvement_rel: float = 0.005          # v5 (user 2026-09-17): same patience rule as MH (>= 0.5 % over the window anchor)
    supervised_family: str = MAIN_FAMILY       # production: the main family only; ENGINEERING rehearsals may name a stand-in family


def truth_channels(unit_id: str, views: Sequence[AgentRoundGraphViewV2], labels, partition: str = "D_fit",
                   allowed_conditions: Sequence[str] = ALLOWED_CONDITIONS) -> List[TruthChannel]:
    """Typed labels per view for one admitted unit; the label dataset already refused non-boolean / inconsistent sidecars."""
    cond = labels.condition(unit_id)
    if cond not in allowed_conditions:
        raise GSAdmissionError(f"{unit_id}: condition {cond} is not admitted to G's supervised fit (CLEAN or main family only)")
    out = []
    for v in views:
        lab = torch.tensor([labels.label(unit_id, a, int(v.checkpoint_index)) for a in v.actor_ids], dtype=torch.bool)
        out.append(TruthChannel(v.view_id, tuple(v.actor_ids), lab, LABEL_NAME, partition))
    return out


def admit(units: Sequence[str], labels, allowed_units: Sequence[str], task_of: Mapping[str, int], fit_tasks: Sequence[int], monitor_tasks: Sequence[int],
          monitor_units: Optional[Sequence[str]] = None, allowed_conditions: Sequence[str] = ALLOWED_CONDITIONS) -> Dict[str, List[str]]:
    """``monitor_units`` (explicit list, e.g. a held-out fraction of D_fit blocks with their clean and main-family members) takes
    precedence over task-based monitoring; units in it never enter the optimizer."""
    allowed = set(allowed_units)
    bad = sorted(set(units) - allowed)
    if bad:
        raise GSAdmissionError(f"{len(bad)} unit(s) outside the D_fit CLEAN+main-family allowlist (first: {bad[0]})")
    for u in units:
        if labels.condition(u) not in allowed_conditions:
            raise GSAdmissionError(f"{u}: condition {labels.condition(u)} refused")
    if monitor_units is not None:
        ms = set(monitor_units)
        opt = [u for u in units if u not in ms and task_of[u] in set(fit_tasks)]
        moni = [u for u in units if u in ms]
        return {"optimizer": opt, "monitor": moni}
    mon = set(int(t) for t in monitor_tasks)
    opt = [u for u in units if task_of[u] in set(fit_tasks) and task_of[u] not in mon]
    moni = [u for u in units if task_of[u] in mon]
    stray = [u for u in units if u not in opt and u not in moni]
    if stray:
        raise GSAdmissionError(f"{len(stray)} unit(s) belong to neither optimizer nor monitor tasks (first: {stray[0]})")
    return {"optimizer": opt, "monitor": moni}


def _batch(views: Sequence[AgentRoundGraphViewV2], truths: Sequence[TruthChannel], device: str):
    from mhguard.view_v2 import loaders as L
    items = [AD.gs_bridge_masked_mean(gs_adapt_fit(v, t)) for v, t in zip(views, truths)]
    ei, _ = L.offset_edge_index([g.edge_index for g in items], [g.x_node.shape[0] for g in items])
    return AD.GSGraphInput("batch", AD.GS_BRIDGE_MASKED_MEAN, torch.cat([g.x_node for g in items]).to(device), ei.to(device), torch.cat([g.edge_attr for g in items]).to(device),
                           torch.cat([g.node_mask for g in items]).to(device), torch.cat([g.y for g in items]).to(device))


def gs_identity(job: GSJob) -> str:
    return hashlib.sha256(json.dumps(asdict(job) | {"device": None}, sort_keys=True, default=str).encode()).hexdigest()


def gs_fit(job: GSJob, views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], labels, allowed_units: Sequence[str], task_of: Mapping[str, int],
           out_dir: Path, monitor_units: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ident = gs_identity(job)
    spec_path, rec_path = out_dir / "JOB_SPEC.json", out_dir / "RUN_RECORD.json"
    if spec_path.is_file() and json.loads(spec_path.read_text())["identity"] != ident:
        raise JobIdentityMismatch("another G job owns this directory")
    _atomic_write_text(spec_path, json.dumps({"schema": "mhguard-p8-gs-job-spec-v1", "identity": ident, "fields": asdict(job)}, indent=1, default=str))
    if job.purpose == "ENGINEERING" and (job.max_updates is None or job.max_updates > 100):
        raise GSAdmissionError("engineering G fits need max_updates <= 100")
    if job.purpose != "ENGINEERING" and (job.parent_experiment_id == "UNBOUND" or job.label_dataset_digest == "UNBOUND"):
        raise GSAdmissionError("production G fit needs parent experiment id and the label dataset digest")
    allowed_conditions = ("CLEAN", job.supervised_family)
    if job.supervised_family != MAIN_FAMILY and job.purpose != "ENGINEERING":
        raise GSAdmissionError(f"supervised family {job.supervised_family} is only admitted in ENGINEERING purpose (production: {MAIN_FAMILY})")
    split = admit(sorted(views_by_unit), labels, allowed_units, task_of, job.fit_tasks, job.monitor_tasks, monitor_units, allowed_conditions=allowed_conditions)
    if rec_path.is_file() and json.loads(rec_path.read_text())["status_and_attempts"]["status"] == "COMPLETED":
        return json.loads(rec_path.read_text())
    set_determinism(job.seeds["model_initialization"])
    dim = int(next(iter(views_by_unit.values()))[0].source_embedding_raw.shape[1])
    model = GSafeguardPaperPort(dim=dim, hidden=job.hidden, heads=job.heads, layers=job.layers, dropout=job.dropout).to(job.device)
    opt = torch.optim.Adam(model.parameters(), lr=job.lr, weight_decay=job.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-5)
    gen = torch.Generator().manual_seed(job.seeds["batching"])
    truths = {u: truth_channels(u, views_by_unit[u], labels, allowed_conditions=allowed_conditions) for u in views_by_unit}
    opt_units, mon_units = split["optimizer"], split["monitor"]
    record = {"schema": "mhguard-p8-gs-run-record-v1", "run_id": job.fit_id, "job_identity": ident, "family": job.family, "config_id": job.config_id,
              "realized_config": {k: v for k, v in asdict(job).items() if k != "seeds"}, "derived_seed": dict(job.seeds), "label_name": LABEL_NAME,
              "admitted": {"optimizer_units": len(opt_units), "monitor_units": len(mon_units), "conditions": sorted({labels.condition(u) for u in views_by_unit})},
              "objective": "NODEWISE_BCE_WITH_LOGITS_OVER_OBSERVABLE_MASK", "status_and_attempts": {"status": "RUNNING", "attempts": [{"kind": "STARTED", "at": time.time()}]}}
    _atomic_write_text(rec_path, json.dumps(record, indent=1, default=str))
    best, best_epoch, bad, history, updates, stopped = float("inf"), None, 0, [], 0, None
    anchor = float("inf")
    best_path = out_dir / "best.pt"

    @torch.no_grad()
    def monitor_loss() -> Optional[float]:
        if not mon_units:
            return None
        model.eval()
        tot, n = 0.0, 0
        for u in mon_units:
            g = _batch(views_by_unit[u], truths[u], job.device)
            tot += float(gs_loss(model(g), g.y, g.node_mask)); n += 1
        model.train()
        return tot / n

    record["realized_config"]["epoch_definition"] = "EPISODE_PASS_ONE_RANDOM_CHECKPOINT"
    record["realized_config"]["updates_per_epoch_realized"] = -(-len(opt_units) // job.batch_units)
    for epoch in range(job.epochs_max):
        model.train()
        losses = []
        order = torch.randperm(len(opt_units), generator=gen).tolist()
        for start in range(0, len(order), job.batch_units):
            if job.max_updates is not None and updates >= job.max_updates:
                stopped = "ENGINEERING_UPDATE_CAP"; break
            vs, ts = [], []
            for i in order[start:start + job.batch_units]:
                u = opt_units[i]
                k = int(torch.randint(0, len(views_by_unit[u]), (1,), generator=gen))
                vs.append(views_by_unit[u][k]); ts.append(truths[u][k])
            g = _batch(vs, ts, job.device)
            loss = gs_loss(model(g), g.y, g.node_mask)
            if not torch.isfinite(loss):
                record["status_and_attempts"]["status"] = "TECHNICAL_BLOCKED"
                record["status_and_attempts"]["attempts"].append({"kind": "NONFINITE_LOSS", "epoch": epoch, "at": time.time()})
                _atomic_write_text(rec_path, json.dumps(record, indent=1, default=str))
                return record
            opt.zero_grad(set_to_none=True); loss.backward()
            if job.grad_clip_norm is not None:
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), float(job.grad_clip_norm))
            else:                                                       # finite-gradient check without touching the gradient (native G: no clipping)
                grads = [p.grad.detach() for p in model.parameters() if p.grad is not None]
                gn = torch.norm(torch.stack([g.norm() for g in grads])) if grads else torch.tensor(0.0)
            if not torch.isfinite(gn):
                record["status_and_attempts"]["status"] = "TECHNICAL_BLOCKED"
                record["status_and_attempts"]["attempts"].append({"kind": "NONFINITE_GRADIENT", "epoch": epoch, "at": time.time()})
                _atomic_write_text(rec_path, json.dumps(record, indent=1, default=str))
                return record
            opt.step(); updates += 1; losses.append(float(loss.detach()))
        sched.step()
        entry = {"epoch": epoch, "updates": updates, "mean_loss": float(np.mean(losses)) if losses else None}
        if (epoch + 1) % job.eval_every == 0 or stopped or epoch + 1 == job.epochs_max:
            ml = monitor_loss()
            entry["monitor_loss"] = ml
            best, anchor, bad, ckpt_improved, reset = patience_update(best, anchor, bad, ml, job.min_improvement_rel)
            entry["patience"] = {"anchor": (None if anchor == float("inf") else anchor), "bad_evals": bad, "reset": reset, "min_improvement_rel": job.min_improvement_rel}
            if ckpt_improved:
                best_epoch = epoch
                _atomic_torch_save({"model": model.state_dict(), "epoch": epoch, "monitor_loss": ml, "job_identity": ident}, best_path)
        history.append(entry)
        if stopped or bad >= job.patience:
            stopped = stopped or "PATIENCE"; break
    if not best_path.is_file():
        _atomic_torch_save({"model": model.state_dict(), "epoch": history[-1]["epoch"] if history else -1, "monitor_loss": None, "job_identity": ident}, best_path)
        best_epoch = history[-1]["epoch"] if history else -1
    record["status_and_attempts"]["status"] = "COMPLETED"
    record["status_and_attempts"]["attempts"].append({"kind": "COMPLETED", "stop_reason": stopped or "EPOCHS_MAX", "at": time.time()})
    record["selected_checkpoint_and_model_artifact_uri"] = {"best_epoch": best_epoch, "best_monitor_loss": None if best == float("inf") else best, "weights_sha256": _sha_file(best_path)}
    record["fit_summary"] = {"updates": updates, "epochs_run": len(history), "history": history, "counts_toward_p8_quota": job.budget_line != "ENGINEERING_SMOKE"}
    _atomic_write_text(rec_path, json.dumps(record, indent=1, default=str))
    return json.loads(rec_path.read_text())


def gs_score_view(model: GSafeguardPaperPort, view: AgentRoundGraphViewV2, device: str = "cpu", **forbidden) -> ScoreRecord:
    """Inference signature: no truth, no labels. Any truth-like keyword is refused."""
    if forbidden:
        raise PermissionError(f"the G score path takes no truth/labels; refused keywords {sorted(forbidden)}")
    return score_gs(model, view, device)
