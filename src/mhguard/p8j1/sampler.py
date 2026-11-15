"""Episode-pass epochs (user decision 2026-09-14): one epoch visits every optimizer episode exactly once in a
shuffled order, drawing ONE random scorable checkpoint per visit. D_fit holds 10 clean episodes per task, so a pass is
task-balanced by construction and no episode is over-represented by its number of checkpoints (P8 §5). The older
task->episode->checkpoint sampler with replacement is kept for engineering only.

Monitor tasks are structurally excluded from optimizer batches (monitor = D_dev clean, user 2026-09-14). The monitor set is one fixed
corrupted copy per monitor-task clean episode (drawn once with the monitor_set seed, never
re-resampled per epoch); its loss is evaluated in eval mode every ``eval_every`` epochs and the
best epoch is the lowest monitor loss. Monitor losses are never compared across different L objectives.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from mhguard.view_v2 import adapters as AD
from mhguard.view_v2.training_smoke import _to_device
from mhguard.view_v2.view_builder import AgentRoundGraphViewV2

from . import batching as BT
from . import corruption as CO
from .cells import CellConfig
from .losses import BatchItem, p8j1_loss
from .model import MHGuardP8J1


class TaskBalancedSampler:
    def __init__(self, views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], task_of_unit: Mapping[str, int],
                 fit_tasks: Sequence[int], monitor_tasks: Sequence[int], seed: int):
        self.units_by_task: Dict[int, List[str]] = {}
        for u, t in task_of_unit.items():
            if t in monitor_tasks:
                continue
            if t in fit_tasks:
                self.units_by_task.setdefault(int(t), []).append(u)
        self.tasks = sorted(self.units_by_task)
        if not self.tasks:
            raise ValueError("no fit task with episodes")
        self.views_by_unit = views_by_unit
        self.monitor_tasks = set(int(t) for t in monitor_tasks)
        self.gen = torch.Generator().manual_seed(seed)

    def draw(self, batch: int) -> List[Tuple[str, AgentRoundGraphViewV2]]:
        out = []
        for _ in range(batch):
            t = self.tasks[int(torch.randint(0, len(self.tasks), (1,), generator=self.gen))]
            units = self.units_by_task[t]
            u = units[int(torch.randint(0, len(units), (1,), generator=self.gen))]
            vs = [v for v in self.views_by_unit[u] if bool(v.actor_scorable_mask.any())]
            v = vs[int(torch.randint(0, len(vs), (1,), generator=self.gen))]
            out.append((u, v))
        return out


class EpisodePassSampler:
    """epoch = one shuffled pass over the optimizer episodes; each visit contributes one random checkpoint view that has
    at least one scorable actor. updates_per_epoch = ceil(n_episodes / batch); the last batch may be smaller."""

    def __init__(self, views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], task_of_unit: Mapping[str, int],
                 fit_tasks: Sequence[int], monitor_tasks: Sequence[int], seed: int):
        mon, fit = {int(t) for t in monitor_tasks}, {int(t) for t in fit_tasks}
        self.views_by_unit = {u: [v for v in vs if bool(v.actor_scorable_mask.any())] for u, vs in views_by_unit.items()}
        self.units = sorted(u for u, t in task_of_unit.items() if int(t) in fit and int(t) not in mon and self.views_by_unit.get(u))
        if not self.units:
            raise ValueError("no fit episode with a scorable checkpoint")
        self.tasks = sorted({int(task_of_unit[u]) for u in self.units})
        self.gen = torch.Generator().manual_seed(seed)

    def updates_per_epoch(self, batch: int) -> int:
        return -(-len(self.units) // int(batch))

    def epoch_batches(self, batch: int) -> List[List[Tuple[str, AgentRoundGraphViewV2]]]:
        order = torch.randperm(len(self.units), generator=self.gen).tolist()
        out = []
        for i in range(0, len(order), int(batch)):
            items = []
            for j in order[i:i + int(batch)]:
                u = self.units[j]
                vs = self.views_by_unit[u]
                items.append((u, vs[int(torch.randint(0, len(vs), (1,), generator=self.gen))]))
            out.append(items)
        return out

    def draw(self, batch: int) -> List[Tuple[str, AgentRoundGraphViewV2]]:
        """Compatibility: one random batch (engineering monitors only)."""
        return self.epoch_batches(batch)[0][:batch]


@dataclass
class MonitorSet:
    items: List[Tuple[AgentRoundGraphViewV2, AgentRoundGraphViewV2, CO.CorruptionRecord]]

    @staticmethod
    def build(cfg: CellConfig, views_by_unit: Mapping[str, Sequence[AgentRoundGraphViewV2]], task_of_unit: Mapping[str, int],
              monitor_tasks: Sequence[int], seed: int, alpha: float, corrupt_kwargs: Optional[Dict[str, Any]] = None) -> "MonitorSet":
        """``corrupt_kwargs`` (refinement study 2026-09-20): the document's recipe constants and per-recipe strengths, so the fixed
        monitor corruption uses the same definition as the optimizer batches (base strengths, curriculum multiplier 1)."""
        gen = torch.Generator().manual_seed(seed)
        units = sorted(u for u, t in task_of_unit.items() if t in set(monitor_tasks))
        pool = CO.DonorPool.from_views([views_by_unit[u][-1] for u in units]) if units else None
        items = []
        for u in units:
            v = views_by_unit[u][-1]
            recipe = CO.draw_recipe(cfg.recipe_weights(), gen)
            vc, rec = CO.corrupt_view(v, recipe, gen, alpha=alpha, donor_pool=pool, **(corrupt_kwargs or {}))
            items.append((v, vc, rec))
        return MonitorSet(items)

    @torch.no_grad()
    def loss(self, model: MHGuardP8J1, cfg: CellConfig, tau: float, device: str, chunk: int = 40) -> Dict[str, float]:
        was_training = model.training
        model.eval()
        batch = []
        for i0 in range(0, len(self.items), chunk):                  # batched forward (2026-09-17): merged graphs, per-graph slices, same loss
            part = self.items[i0:i0 + chunk]
            cis = [AD.adapt_mh_v2(v, cfg.relation) for v, _, _ in part]
            kis = [AD.adapt_mh_v2(vc, cfg.relation) for _, vc, _ in part]
            mc, gc, nac, nec = BT.merge_inputs(cis)
            mk, gk, nak, nek = BT.merge_inputs(kis)
            mc, mk = _to_device(mc, device), _to_device(mk, device)
            oc = BT.split_output(model(mc, graph_index=gc), nac, nec)
            ok = BT.split_output(model(mk, graph_index=gk), nak, nek)
            roles = torch.split(mc.actor_role_index, nac)
            batch += [BatchItem(oc[j], ok[j], part[j][2], roles[j]) for j in range(len(part))]
        loss, rep = p8j1_loss(cfg, batch, tau)
        if was_training:
            model.train()
        rep["monitor_loss"] = float(loss)
        return rep
