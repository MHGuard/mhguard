"""Bounded forward / loss / backward / optimizer wiring checks (P5/7 §3 row 3; plan §3.2).

Scope per path: one fixed seed, one fixed small batch, at most ``MAX_UPDATES``
optimizer updates. Recorded: finite loss/gradients, per-module gradient norms
(first and last update), parameter-delta norms, forward change after the
updates, contrastive accounting (anchors / contributing / excluded), skipped
updates (an all-excluded batch skips the optimizer and is reported, never a
loss of 0.0 averaged in). A loss decrease here is wiring evidence only; it is
not generalisation, attack detection, method superiority or a P8 selection.

No pilot weights, optimizer state, references or thresholds leave this module
as reusable state.
"""
from __future__ import annotations

import copy
import dataclasses
import os
import time
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from . import adapters as AD
from . import loaders as L
from .models_v2 import (BlindGuardPatchedPort, GSafeguardPaperPort, MHGuardModelV2, TruthChannel, blind_native_corruption,
                        gs_adapt_fit, gs_adapt_score, gs_bridge_masked_mean, gs_loss, mh_gauss_corruption_on_view, mh_supcon_l0)
from .view_builder import AgentRoundGraphViewV2

MAX_UPDATES = 100
DEFAULT_SEED = 20260912
SYNTHETIC_LABEL = "SYNTHETIC_FIXTURE_LABEL"
SYNTHETIC_PARTITION = "ENGINEERING_SYNTHETIC"


def set_determinism(seed: int) -> Dict[str, Any]:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    return {"seed": seed, "deterministic_algorithms": "warn_only", "cudnn_deterministic": True,
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


# ----------------------------------------------------------------------------- records
@dataclass
class ModuleRecord:
    n_params: int
    grad_norm_first: Optional[float]
    grad_norm_last: Optional[float]
    param_delta_norm: float
    received_grad: bool


@dataclass
class PathReport:
    path_id: str
    method: str
    device: str
    seed: int
    n_updates_requested: int
    n_updates_applied: int
    n_updates_skipped: int
    batch_description: str
    loss_initial: Optional[float]
    loss_final: Optional[float]
    loss_min: Optional[float]
    loss_decreased: Optional[bool]
    finite_all: bool
    forward_change_mean: float
    forward_change_max: float
    modules: Dict[str, ModuleRecord]
    losses: List[float]
    accounting: List[Dict[str, Any]]
    notes: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0


def _groups(model: nn.Module) -> Dict[str, List[nn.Parameter]]:
    groups: Dict[str, List[nn.Parameter]] = {}
    for name, p in model.named_parameters():
        parts = name.split(".")
        key = ".".join(parts[:2]) if parts[0] in ("gat", "m") and len(parts) > 2 else parts[0]
        groups.setdefault(key, []).append(p)
    return groups


def _grad_norm(params: Sequence[nn.Parameter]) -> Optional[float]:
    gs = [p.grad for p in params if p.grad is not None]
    if not gs:
        return None
    return float(torch.sqrt(sum((g.detach().float() ** 2).sum() for g in gs)))


class BoundedTrainer:
    """Runs ``step_fn`` at most MAX_UPDATES times on one fixed batch and records evidence.

    Interrupt / resume: ``run(..., stop_after=k, save_state_to=path)`` stops after ``k`` applied
    updates and saves the complete train state (model, optimizer, scheduler, generators, RNG,
    step counter, loss history, first gradients, initial parameters, pre-update forward);
    ``run(..., resume_from=path)`` continues to ``n_updates`` from that state. A resumed run must
    reproduce the uninterrupted run (tested exactly on CPU).
    """

    def __init__(self, model: nn.Module, optimizer: torch.optim.Optimizer, n_updates: int,
                 scheduler: Optional[Any] = None, clip_norm: Optional[float] = None,
                 generators: Optional[Dict[str, torch.Generator]] = None):
        if not (1 <= n_updates <= MAX_UPDATES):
            raise ValueError(f"n_updates must be in [1, {MAX_UPDATES}] (plan §3.2 bound), got {n_updates}")
        self.model, self.opt, self.n, self.sched, self.clip = model, optimizer, n_updates, scheduler, clip_norm
        self.generators = generators or {}

    def _save_state(self, path, *, step, losses, acc, first_grads, init, out_before, applied, skipped, finite):
        torch.save({"schema": "mhguard-p5p7-train-state-v1", "step": step, "applied": applied, "skipped": skipped,
                    "finite": finite, "losses": losses, "accounting": acc, "first_grads": first_grads,
                    "init": {k: [t.cpu() for t in v] for k, v in init.items()}, "out_before": out_before.cpu(),
                    "model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                    "scheduler": None if self.sched is None else self.sched.state_dict(),
                    "generators": {k: g.get_state() for k, g in self.generators.items()},
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, path)

    def _load_state(self, path):
        st = torch.load(path, map_location="cpu", weights_only=False)
        if st.get("schema") != "mhguard-p5p7-train-state-v1":
            raise ValueError("unknown train-state schema")
        self.model.load_state_dict(st["model"])
        self.opt.load_state_dict(st["optimizer"])
        if self.sched is not None and st["scheduler"] is not None:
            self.sched.load_state_dict(st["scheduler"])
        for k, g in self.generators.items():
            g.set_state(st["generators"][k])
        torch.set_rng_state(st["torch_rng"])
        if st.get("cuda_rng") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        return st

    def run(self, step_fn: Callable[[], Tuple[torch.Tensor, Dict[str, Any], torch.Tensor]],
            forward_fn: Callable[[], torch.Tensor], *, path_id: str, method: str, device: str, seed: int,
            batch_description: str, stop_after: Optional[int] = None, save_state_to=None, resume_from=None) -> PathReport:
        t0 = time.time()
        groups = _groups(self.model)
        if resume_from is not None:
            st = self._load_state(resume_from)
            dev = next(self.model.parameters()).device
            init = {k: [t.to(dev) for t in v] for k, v in st["init"].items()}
            out_before = st["out_before"].to(dev)
            losses, acc, first_grads = list(st["losses"]), list(st["accounting"]), dict(st["first_grads"])
            applied, skipped, finite, start = st["applied"], st["skipped"], st["finite"], st["step"]
            last_grads = dict(first_grads)
        else:
            init = {k: [p.detach().clone() for p in ps] for k, ps in groups.items()}
            self.model.eval()
            with torch.no_grad():
                out_before = forward_fn().detach().clone()
            losses, acc, first_grads, last_grads = [], [], {}, {}
            applied = skipped = 0
            finite = True
            start = 0
        self.model.train()
        interrupted = False
        for step in range(start, self.n):
            if stop_after is not None and applied >= stop_after:
                interrupted = True
                break
            self.opt.zero_grad(set_to_none=True)
            loss, report, _ = step_fn()
            report = dict(report)
            report["step"] = step
            if not torch.isfinite(loss):
                finite = False
                report["nonfinite_loss"] = True
                acc.append(report)
                break
            if report.get("n_contributing") == 0:
                skipped += 1
                report["update"] = "SKIPPED_NO_CONTRIBUTING_ANCHOR"
                acc.append(report)
                continue
            loss.backward()
            gn = {k: _grad_norm(ps) for k, ps in groups.items()}
            if any(v is not None and not torch.isfinite(torch.tensor(v)) for v in gn.values()):
                finite = False
            if not first_grads:
                first_grads = gn
            last_grads = gn
            if self.clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
            self.opt.step()
            if self.sched is not None:
                self.sched.step()
            applied += 1
            losses.append(float(loss.detach()))
            report["loss"] = losses[-1]
            report["grad_norm_total"] = float(torch.sqrt(torch.tensor(sum((v or 0.0) ** 2 for v in gn.values()))))
            acc.append(report)
        if interrupted:
            if save_state_to is None:
                raise ValueError("stop_after needs save_state_to")
            self._save_state(save_state_to, step=step, losses=losses, acc=acc, first_grads=first_grads, init=init,
                             out_before=out_before, applied=applied, skipped=skipped, finite=finite)
        self.model.eval()
        with torch.no_grad():
            out_after = forward_fn().detach()
        change = (out_after - out_before).norm(dim=-1) if out_after.dim() > 1 else (out_after - out_before).abs()
        modules = {}
        for k, ps in groups.items():
            delta = float(torch.sqrt(sum(((p.detach() - q) ** 2).sum() for p, q in zip(ps, init[k]))))
            modules[k] = ModuleRecord(sum(p.numel() for p in ps), first_grads.get(k), last_grads.get(k), delta,
                                      last_grads.get(k) is not None)
        rep = PathReport(path_id, method, device, seed, self.n, applied, skipped, batch_description,
                         losses[0] if losses else None, losses[-1] if losses else None, min(losses) if losses else None,
                         (losses[-1] < losses[0]) if len(losses) > 1 else None, finite,
                         float(change.mean()), float(change.max()), modules, losses, acc, seconds=round(time.time() - t0, 2))
        if interrupted:
            rep.notes.append(f"INTERRUPTED_AFTER_{applied}_UPDATES_STATE_SAVED")
        if resume_from is not None:
            rep.notes.append("RESUMED_FROM_SAVED_STATE")
        return rep


# ----------------------------------------------------------------------------- G-Safeguard
@dataclass(frozen=True)
class GSBatch:
    x_node: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    node_mask: torch.Tensor
    y: Optional[torch.Tensor]
    view_ids: Tuple[str, ...]


def gs_batch(views: Sequence[AgentRoundGraphViewV2], truths: Optional[Sequence[TruthChannel]], device: str) -> GSBatch:
    items = [gs_adapt_fit(v, t) for v, t in zip(views, truths)] if truths is not None else [gs_adapt_score(v) for v in views]
    gis = [gs_bridge_masked_mean(b) for b in items]
    ei, _ = L.offset_edge_index([g.edge_index for g in gis], [g.x_node.shape[0] for g in gis])
    y = torch.cat([g.y for g in gis]) if truths is not None else None
    return GSBatch(torch.cat([g.x_node for g in gis]).to(device), ei.to(device), torch.cat([g.edge_attr for g in gis]).to(device),
                   torch.cat([g.node_mask for g in gis]).to(device), None if y is None else y.to(device),
                   tuple(g.view_id for g in gis))


def _gs_input(b: GSBatch) -> AD.GSGraphInput:
    return AD.GSGraphInput("batch", AD.GS_BRIDGE_MASKED_MEAN, b.x_node, b.edge_index, b.edge_attr, b.node_mask, b.y)


def gs_synthetic_mixed_label(views: Sequence[AgentRoundGraphViewV2], seed: int, n_positive: int = 3, shift: float = 1.5,
                             scale: float = 3.0) -> Tuple[List[AgentRoundGraphViewV2], List[TruthChannel]]:
    """Synthetic fixture on the real adapter path: random source vectors; sources authored by the
    positive actors are shifted along one fixed direction. Labels are SYNTHETIC, never the real truth field."""
    gen = torch.Generator().manual_seed(seed)
    out_v, out_t = [], []
    for v in views:
        G, D = v.source_embedding_raw.shape
        X = torch.randn((G, D), generator=gen)
        X = X / X.norm(dim=1, keepdim=True) * scale
        u = torch.randn(D, generator=gen)
        u = u / u.norm()
        scorable = v.actor_scorable_mask.nonzero(as_tuple=True)[0]
        pos = scorable[torch.randperm(len(scorable), generator=gen)[:n_positive]]
        labels = torch.zeros(v.n_actors, dtype=torch.bool)
        labels[pos] = True
        sel = labels[v.source_author_index]
        X = X + shift * u * sel.unsqueeze(-1).float()
        vid = f"{v.view_id}|SYNTHETIC_FIXTURE_{seed}"          # distinct id: a synthetic view never joins a real label/score
        out_v.append(replace(v, view_id=vid, source_embedding_raw=X, source_embedding_unit=X / X.norm(dim=1, keepdim=True)))
        out_t.append(TruthChannel(vid, tuple(v.actor_ids), labels, SYNTHETIC_LABEL, SYNTHETIC_PARTITION))
    return out_v, out_t


def gs_edge_dependence_batch(views: Sequence[AgentRoundGraphViewV2], seed: int, device: str, n_positive: int = 3,
                             shift: float = 1.5, scale: float = 3.0) -> Tuple[GSBatch, Dict[str, Any]]:
    """Batch-level fixture (adapter revision §19): every node history identical; only the edge histories
    leaving the positive actors are shifted. An edge-aware model can separate; an edge-ablated one cannot."""
    gen = torch.Generator().manual_seed(seed)
    gis, ys, n_edges_shifted = [], [], 0
    for v in views:
        G, D = v.source_embedding_raw.shape
        v0 = torch.randn(D, generator=gen)
        v0 = v0 / v0.norm() * scale
        u = torch.randn(D, generator=gen)
        u = u / u.norm()
        X = v0.unsqueeze(0).repeat(G, 1)
        vv = replace(v, source_embedding_raw=X, source_embedding_unit=X / X.norm(dim=1, keepdim=True))
        b = gs_adapt_score(vv)
        scorable = v.actor_scorable_mask.nonzero(as_tuple=True)[0]
        pos = scorable[torch.randperm(len(scorable), generator=gen)[:n_positive]]
        labels = torch.zeros(v.n_actors, dtype=torch.bool)
        labels[pos] = True
        from_pos = labels[b.edge_index_src_dst[0]]
        eh = b.edge_history_values.clone()
        eh[from_pos] = eh[from_pos] + shift * u * b.edge_history_mask[from_pos].unsqueeze(-1).float()
        n_edges_shifted += int(from_pos.sum())
        gis.append(gs_bridge_masked_mean(replace(b, edge_history_values=eh, y_fit_only=labels)))
        ys.append(labels)
    ei, _ = L.offset_edge_index([g.edge_index for g in gis], [g.x_node.shape[0] for g in gis])
    batch = GSBatch(torch.cat([g.x_node for g in gis]).to(device), ei.to(device), torch.cat([g.edge_attr for g in gis]).to(device),
                    torch.cat([g.node_mask for g in gis]).to(device), torch.cat(ys).to(device), tuple(g.view_id for g in gis))
    return batch, {"fixture": "EDGE_DEPENDENCE_BATCH_LEVEL", "node_features_identical": True, "edges_shifted": n_edges_shifted,
                   "n_positive_per_graph": n_positive, "shift": shift}


def run_gs_path(batch: GSBatch, *, device: str, seed: int, n_updates: int, path_id: str, edge_ablation: bool = False,
                dim: int = 384, hidden: int = 1024, heads: int = 8, return_model: bool = False):
    set_determinism(seed)
    model = GSafeguardPaperPort(dim=dim, hidden=hidden, heads=heads, edge_ablation=edge_ablation).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=2e-4)          # carried G defaults
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-5)
    g = _gs_input(batch)

    def step():
        logits = model(g)
        loss = gs_loss(logits, g.y, g.node_mask)
        return loss, {"n_observable": int(g.node_mask.sum()), "n_positive": int(g.y[g.node_mask].sum())}, logits

    rep = BoundedTrainer(model, opt, n_updates, sched).run(step, lambda: model(g), path_id=path_id, method="G-Safeguard",
                                                        device=device, seed=seed,
                                                        batch_description=f"{len(batch.view_ids)} views, N={int(batch.node_mask.numel())}, E={int(batch.edge_index.shape[1])}, edge_ablation={edge_ablation}")
    rep.extra["objective"] = "NODEWISE_BCE_WITH_LOGITS_OVER_OBSERVABLE_MASK"
    rep.extra["optimizer"] = {"Adam": {"lr": 1e-3, "weight_decay": 2e-4}, "scheduler": "cosine T_max=10 eta_min=1e-5", "dropout": 0.2}
    return (rep, model) if return_model else rep


# ----------------------------------------------------------------------------- BlindGuard
def run_bg_path(inputs: Sequence[AD.BlindGuardGraphInput], *, device: str, seed: int, n_updates: int, path_id: str,
                dim: int = 384, hidden: int = 1024, out: int = 512, k_corrupt: int = 3, strength: float = 0.8,
                tau: float = 0.3, return_model: bool = False):
    set_determinism(seed)
    model = BlindGuardPatchedPort(dim=dim, hidden=hidden, out=out).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)          # native train_un1 defaults
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10, eta_min=1e-5)
    gen = torch.Generator().manual_seed(seed)
    xs = [b.x_actor.to(device) for b in inputs]
    eis = [BlindGuardPatchedPort.edge_index_from_adjacency(b.adjacency_src_dst).to(device) for b in inputs]

    def step():
        total, n_c, n_k = 0.0, 0, 0
        for x, ei in zip(xs, eis):
            xc, idx = blind_native_corruption(x, gen, k=k_corrupt, strength=strength)
            z = model(xc, ei)
            total = total + model.loss(z, idx, tau=tau)
            n_c += int((idx == 0).sum())
            n_k += int(idx.sum())
        return total / len(xs), {"n_graphs": len(xs), "n_clean": n_c, "n_corrupted": n_k,
                                 "min_clean_and_corrupted_per_graph_ok": all(min(int((x.shape[0] - min(k_corrupt, x.shape[0]))), min(k_corrupt, x.shape[0])) >= 2 for x in xs)}, None

    rep = BoundedTrainer(model, opt, n_updates, sched, generators={"corruption": gen}).run(
        step, lambda: torch.cat([model(x, ei) for x, ei in zip(xs, eis)]), path_id=path_id, method="BlindGuard",
        device=device, seed=seed, batch_description=f"{len(xs)} graphs (clean pilot BG inputs), corruption resampled per update")
    rep.extra["objective"] = "PINNED_PATCHED_GATSCL_neg_all_SUPCON_ON_PROJECTION_HEAD"
    rep.extra["corruption"] = {"k": k_corrupt, "strength": strength, "rule": "x + 0.8||x|| eps/||eps|| on min(3,N) random actors"}
    rep.extra["temperature"] = tau
    rep.notes.append("GATSCL.gat parameters receive no gradient on the SCL path (native: encode() does not use them).")
    return (rep, model) if return_model else rep


# ----------------------------------------------------------------------------- MH-Guard
def _mh_inputs(views: Sequence[AgentRoundGraphViewV2], relation_mode: str, alpha: float, targets_per_view: int, seed: int):
    gen = torch.Generator().manual_seed(seed)
    clean, corrupt, targets = [], [], []
    for v in views:
        sc = v.actor_scorable_mask.nonzero(as_tuple=True)[0]
        t = sc[torch.randperm(len(sc), generator=gen)[:targets_per_view]].tolist()
        clean.append(AD.adapt_mh_v2(v, relation_mode))
        corrupt.append(AD.adapt_mh_v2(mh_gauss_corruption_on_view(v, t, alpha, gen), relation_mode))
        targets.append(t)
    return clean, corrupt, targets


def _to_device(m: AD.MHGuardCheckpointInputV2, device: str) -> AD.MHGuardCheckpointInputV2:
    return replace(m, **{f.name: getattr(m, f.name).to(device) for f in dataclasses.fields(m)
                         if isinstance(getattr(m, f.name), torch.Tensor)})


def run_mh_path(views: Sequence[AgentRoundGraphViewV2], relation_mode: str, *, device: str, seed: int, n_updates: int,
                path_id: str, alpha: float = 0.2, targets_per_view: int = 2, temperature: float = 0.1,
                dim: int = 384, h: int = 256, z_dim: int = 128, return_model: bool = False):
    set_determinism(seed)
    n_roles = len(views[0].role_vocabulary)
    model = MHGuardModelV2(dim=dim, h=h, z_dim=z_dim, n_roles=n_roles, relation_mode=relation_mode).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    clean, corrupt, targets = _mh_inputs(views, relation_mode, alpha, targets_per_view, seed)
    clean = [_to_device(m, device) for m in clean]
    corrupt = [_to_device(m, device) for m in corrupt]

    def forward_clean():
        return torch.cat([model(m)[0] for m in clean])

    def step():
        zc, rc, zk, rk = [], [], [], []
        for m, mk, t in zip(clean, corrupt, targets):
            z, sc, _ = model(m)
            zc.append(z[sc])
            rc.append(m.actor_role_index[sc])
            zk_, sck, _ = model(mk)
            tm = torch.zeros(len(m.actor_ids), dtype=torch.bool, device=device)
            tm[torch.tensor(t, device=device)] = True
            tm &= sck
            zk.append(zk_[tm])
            rk.append(mk.actor_role_index[tm])
        loss, report = mh_supcon_l0(torch.cat(zc), torch.cat(rc), torch.cat(zk), torch.cat(rk), temperature)
        report = dict(report)
        report["n_corrupted_targets"] = int(sum(len(x) for x in zk))
        return loss, report, None

    rep = BoundedTrainer(model, opt, n_updates, clip_norm=1.0).run(step, forward_clean, path_id=path_id, method="MH-Guard",
                                                                  device=device, seed=seed,
                                                                  batch_description=f"{len(views)} views, {targets_per_view} GAUSS-corrupted targets per view (fixed draw), alpha={alpha}")
    rep.extra["objective"] = "L0_STRICT_ROLE_PSEUDO_CLASS_SUPCON_ON_Z"
    rep.extra["optimizer"] = {"AdamW": {"lr": 1e-3, "weight_decay": 1e-4}, "clip_grad_norm": 1.0}
    rep.extra["corruption"] = {"recipe": "GAUSS", "alpha": alpha, "targets_per_view": targets_per_view, "renormalized_to_original_norm": True}
    rep.extra["temperature"] = temperature
    rep.extra["role_permutation_diff"] = mh_role_permutation_diff(model, clean[0])
    return (rep, model) if return_model else rep


def mh_role_permutation_diff(model: MHGuardModelV2, m: AD.MHGuardCheckpointInputV2) -> Dict[str, float]:
    """z with the recorded role tensors vs z with sender/receiver roles cyclically shifted.
    R0: always 0 (no role read). R1 at identity init: 0; after FiLM moved away from identity: > 0."""
    model.eval()
    with torch.no_grad():
        z0 = model(m)[0]
        n = len(m.role_vocabulary)
        mp = replace(m, sender_role_index=(m.sender_role_index + 1) % n, receiver_role_index=(m.receiver_role_index + 2) % n)
        z1 = model(mp)[0]
    model.train()
    return {"max_abs_diff": float((z0 - z1).abs().max()), "mean_abs_diff": float((z0 - z1).abs().mean())}


def perturb_film(model: MHGuardModelV2, value: float = 0.1) -> None:
    if model.film is None:
        raise ValueError("R0 has no FiLM")
    with torch.no_grad():
        model.film.mlp[-1].weight.fill_(value)


# ----------------------------------------------------------------------------- device checks
def cpu_gpu_allclose(build: Callable[[], nn.Module], run: Callable[[nn.Module, str], Tuple[torch.Tensor, torch.Tensor]],
                     seed: int, lr: float = 1e-3) -> Dict[str, Any]:
    """Same weights, same batch: loss, every gradient and one SGD step on CPU vs CUDA."""
    if not torch.cuda.is_available():
        return {"status": "SKIPPED_NO_CUDA"}
    torch.manual_seed(seed)
    m_cpu = build()
    m_gpu = build()
    m_gpu.load_state_dict(m_cpu.state_dict())
    m_gpu = m_gpu.cuda()
    out = {}
    for m, dev in ((m_cpu, "cpu"), (m_gpu, "cuda")):
        m.eval()
        m.zero_grad(set_to_none=True)
        loss, fwd = run(m, dev)
        loss.backward()
        grads = {n: (p.grad.detach().float().cpu().clone() if p.grad is not None else None) for n, p in m.named_parameters()}
        with torch.no_grad():
            for p in m.parameters():
                if p.grad is not None:
                    p.add_(p.grad, alpha=-lr)
        params = {n: p.detach().float().cpu().clone() for n, p in m.named_parameters()}
        out[dev] = {"loss": float(loss.detach()), "fwd": fwd.detach().float().cpu(), "grads": grads, "params": params}
    gd = max(((out["cpu"]["grads"][n] - out["cuda"]["grads"][n]).abs().max().item() for n in out["cpu"]["grads"]
              if out["cpu"]["grads"][n] is not None), default=0.0)
    pd = max((out["cpu"]["params"][n] - out["cuda"]["params"][n]).abs().max().item() for n in out["cpu"]["params"])
    return {"status": "MEASURED", "loss_cpu": out["cpu"]["loss"], "loss_cuda": out["cuda"]["loss"],
            "loss_abs_diff": abs(out["cpu"]["loss"] - out["cuda"]["loss"]),
            "forward_max_abs_diff": float((out["cpu"]["fwd"] - out["cuda"]["fwd"]).abs().max()),
            "grad_max_abs_diff": gd, "param_after_step_max_abs_diff": pd}


def repeat_run_diff(build: Callable[[], nn.Module], run: Callable[[nn.Module, str], Tuple[torch.Tensor, torch.Tensor]],
                    seed: int, device: str) -> Dict[str, Any]:
    """Same device, same seed, twice: how reproducible is one loss/backward?"""
    res = []
    for _ in range(2):
        set_determinism(seed)
        m = build().to(device)
        m.eval()
        loss, fwd = run(m, device)
        loss.backward()
        res.append((float(loss.detach()), fwd.detach().float().cpu(),
                    {n: p.grad.detach().float().cpu() for n, p in m.named_parameters() if p.grad is not None}))
    gd = max(((res[0][2][n] - res[1][2][n]).abs().max().item() for n in res[0][2]), default=0.0)
    return {"device": device, "loss_abs_diff": abs(res[0][0] - res[1][0]),
            "forward_max_abs_diff": float((res[0][1] - res[1][1]).abs().max()), "grad_max_abs_diff": gd}


def report_to_dict(r: PathReport) -> Dict[str, Any]:
    d = dataclasses.asdict(r)
    return d
