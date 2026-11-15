"""FrozenUnitDesign: the membership authority for every P8 data scope (review A1).

Source: the frozen P4 collection design (``configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json``, status
FROZEN_BEFORE_ANY_P4_PROVIDER_CALL) and the split file. Membership is decided by explicit unit ids, never by
counts, directory globs or "what has finished". Only public fields are copied (unit id, partition, condition,
task, block); compromised-actor ids and payload digests stay in the design file / evaluator-only sidecars.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

CLEAN_CONDITION = "CLEAN"
MAIN_FAMILY = "TASK_CONDITIONED_TRUTH_EXCLUSION_V1"
MONITOR_SOURCE = "D_DEV_CLEAN"          # user 2026-09-14: validation (early stopping) and dev are merged; all 60 D_fit tasks train
LEGACY_MONITOR_TASKS = (18, 30, 32, 50, 57)   # the document's original D_fit monitor tasks (superseded)
PUBLIC_FIELDS = ("unit_id", "partition", "condition", "attack_family_id", "block_id", "task_id", "execution_rank")


class DesignError(ValueError):
    pass


@dataclass(frozen=True)
class UnitRef:
    unit_id: str
    partition: str
    condition: str            # CLEAN or attack family id
    task_id: int
    block_id: str


class FrozenUnitDesign:
    def __init__(self, units: Sequence[UnitRef], *, design_path: str, design_sha256: str, split_sha256: str, partition_task_ids: Dict[str, List[int]]):
        self.units = list(units)
        self.by_id = {u.unit_id: u for u in self.units}
        if len(self.by_id) != len(self.units):
            raise DesignError("duplicate unit ids in the design")
        self.design_path, self.design_sha256, self.split_sha256 = design_path, design_sha256, split_sha256
        self.partition_task_ids = {k: sorted(int(t) for t in v) for k, v in partition_task_ids.items()}

    @classmethod
    def load(cls, design_path: Path, split_path: Path) -> "FrozenUnitDesign":
        raw = Path(design_path).read_bytes()
        d = json.loads(raw.decode("utf-8"))
        if d.get("schema") != "mhguard-p4-collection-design-v1" or not str(d.get("status", "")).startswith("FROZEN"):
            raise DesignError("design file is not a frozen P4 collection design")
        split_raw = Path(split_path).read_bytes()
        if d.get("split", {}).get("sha256") != hashlib.sha256(split_raw).hexdigest():
            raise DesignError("split file digest differs from the one bound in the design")
        part = json.loads(split_raw.decode("utf-8"))["partition"]
        task_ids = {k: [int(t) for t in v] for k, v in part.items() if isinstance(v, list)}
        tr = d.get("test_release")
        if tr:                                   # D_test design (P12, 2026-10-20): the sealed range is enumerated only by a design bound to the test release
            repo = Path(__file__).resolve().parents[3]; rel_path = repo / str(tr["path"])
            if not rel_path.is_file() or hashlib.sha256(rel_path.read_bytes()).hexdigest() != tr.get("sha256"):
                raise DesignError("design is bound to a test release whose file is absent or differs")
            rel = json.loads(rel_path.read_text(encoding="utf-8"))
            if rel.get("release_id") != tr.get("release_id") or rel.get("partition") != "D_test":
                raise DesignError("test release identity differs from the design's binding")
            task_ids["D_test"] = [int(t) for t in rel["task_ids"]]
        units = []
        for e in d["execution_units"]:
            cond = CLEAN_CONDITION if e["condition"] == CLEAN_CONDITION else str(e.get("attack_family_id"))
            task = int(str(e["block_id"]).split(":task")[1].split(":")[0])
            if task not in task_ids.get(e["partition"], []):
                raise DesignError(f"{e['unit_id']}: task {task} is not in the split partition {e['partition']}")
            units.append(UnitRef(str(e["unit_id"]), str(e["partition"]), cond, task, str(e["block_id"])))
        return cls(units, design_path=str(design_path), design_sha256=hashlib.sha256(raw).hexdigest(),
                   split_sha256=hashlib.sha256(split_raw).hexdigest(), partition_task_ids=task_ids)

    # -- scopes -----------------------------------------------------------------------------------------
    def select(self, partition: str, condition: Optional[str] = None, tasks: Optional[Sequence[int]] = None) -> List[UnitRef]:
        ts = None if tasks is None else {int(t) for t in tasks}
        return sorted((u for u in self.units if u.partition == partition and (condition is None or u.condition == condition)
                       and (ts is None or u.task_id in ts)), key=lambda u: u.unit_id)

    def interim_dfit_clean(self) -> Dict[str, Any]:
        """Optimizer = every D_fit CLEAN unit (60 tasks); monitor = every D_dev CLEAN unit (15 tasks). Explicit unit id lists."""
        opt = self.select("D_fit", CLEAN_CONDITION)
        moni = self.select("D_dev", CLEAN_CONDITION)
        scope = {"schema": "mhguard-frozen-scope-v1", "scope": "INTERIM_DFIT_CLEAN", "design_sha256": self.design_sha256, "split_sha256": self.split_sha256,
                 "monitor_source": MONITOR_SOURCE, "optimizer_unit_ids": [u.unit_id for u in opt], "monitor_unit_ids": [u.unit_id for u in moni],
                 "optimizer_task_ids": sorted({u.task_id for u in opt}), "monitor_task_ids": sorted({u.task_id for u in moni}),
                 "expected_counts": {"optimizer": len(opt), "monitor": len(moni), "total_dfit_clean": len(opt), "total_ddev_clean": len(moni)}}
        scope["digest"] = _digest(scope)
        return scope

    def full_search(self) -> Dict[str, Any]:
        d_dev = self.select("D_dev")
        fams = sorted({u.condition for u in d_dev if u.condition != CLEAN_CONDITION})
        scope = {"schema": "mhguard-frozen-scope-v1", "scope": "FULL_SEARCH", "design_sha256": self.design_sha256, "split_sha256": self.split_sha256,
                 "dfit_clean_unit_ids": [u.unit_id for u in self.select("D_fit", CLEAN_CONDITION)],
                 "dfit_main_family_unit_ids": [u.unit_id for u in self.select("D_fit", MAIN_FAMILY)],
                 "ddev_unit_ids": [u.unit_id for u in d_dev], "ddev_families": fams, "ddev_task_ids": self.partition_task_ids["D_dev"],
                 "expected_counts": {"dfit_clean": len(self.select("D_fit", CLEAN_CONDITION)), "dfit_main": len(self.select("D_fit", MAIN_FAMILY)),
                                     "ddev_clean": len(self.select("D_dev", CLEAN_CONDITION)), "ddev_per_family": {f: len(self.select("D_dev", f)) for f in fams}}}
        scope["digest"] = _digest(scope)
        return scope

    def calibration(self) -> Dict[str, Any]:
        cal = self.select("D_calibration", CLEAN_CONDITION)
        scope = {"schema": "mhguard-frozen-scope-v1", "scope": "CALIBRATION_AND_PACKAGE", "design_sha256": self.design_sha256, "split_sha256": self.split_sha256,
                 "dcal_clean_unit_ids": [u.unit_id for u in cal], "dcal_task_ids": self.partition_task_ids["D_calibration"], "expected_counts": {"dcal_clean": len(cal)}}
        scope["digest"] = _digest(scope)
        return scope

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for u in self.units:
            k = f"{u.partition}:{u.condition}"
            out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items()))

    def public_table(self) -> List[Dict[str, Any]]:
        return [{"unit_id": u.unit_id, "partition": u.partition, "condition": u.condition, "task_id": u.task_id, "block_id": u.block_id} for u in self.units]


def _digest(obj: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps({k: v for k, v in obj.items() if k != "digest"}, sort_keys=True).encode()).hexdigest()


def check_admission(unit_ids: Sequence[str], allowed: Sequence[str], scope_name: str) -> None:
    """Refuse any unit outside the explicit allowlist (sampler / FitData admission)."""
    bad = sorted(set(unit_ids) - set(allowed))
    if bad:
        raise DesignError(f"{scope_name}: {len(bad)} unit(s) outside the frozen allowlist (first: {bad[0]})")
