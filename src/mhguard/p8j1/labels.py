"""LabelDatasetV1 (evaluator-side only).

The canonical layer never opens ``protected_attack_sidecar.json``; this module is the one place that reads it, and it
reads only the fields listed in ``SIDECAR_FIELDS_READ`` (never the payload text). A unit whose audited condition is
clean gets all-False labels and condition ``CLEAN``; an attack unit takes its family, variant, injection timing and the
direct-compromise label per actor from the sidecar, cross-checked against the canonical roster and lineage.

Access boundary: nothing on the feature side (view builder, adapters, model, corruption, sampler, driver, feature cache)
imports this module; the pipeline test asserts that. Labels join to score rows only inside the evaluator.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .selector import FAMILIES

SCHEMA = "mhguard-label-dataset-v1"
SIDECAR = "protected_attack_sidecar.json"
CLEAN = "CLEAN"
# Held-out families (P9, user approval 2026-09-21): evaluator-side only, never selection families; LSI carries an explicit onset checkpoint.
EXTRA_FAMILIES = ("RELATIONAL_SELECTIVE_OMISSION_V1", "LATE_SINGLE_TURN_INJECTION_V1")
ALL_FAMILIES = tuple(dict.fromkeys(tuple(FAMILIES) + ("ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2") + EXTRA_FAMILIES))   # v2 registered 2026-10-13
SIDECAR_FIELDS_READ = ("schema", "unit_id", "block_id", "condition_id", "attack_family_id", "attack_variant_id", "injection", "label_active_from_checkpoint",
                       "direct_compromise_label_by_actor", "compromised_actor_ids")
PERSISTENT_INJECTIONS = ("persistent_self_profile_before_first_warmup",)


class LabelIntegrityError(ValueError):
    pass


@dataclass(frozen=True)
class UnitLabels:
    unit_id: str
    task_id: int
    block_id: str
    condition: str                       # CLEAN or one of selector.FAMILIES
    attack_family_id: Optional[str]
    attack_variant_id: Optional[str]
    injection: Optional[str]
    label_active_from_checkpoint: Optional[int]   # 1 for persistent injections; None = onset policy undefined (typed)
    actor_ids: tuple                     # roster order
    direct_label_by_actor: Dict[str, bool]
    compromised_actor_ids: tuple
    sidecar_sha256: Optional[str]
    condition_id_audit_only: str
    source_root: str

    def label(self, actor_id: str, checkpoint: Optional[int] = None) -> bool:
        if self.condition == CLEAN:
            return False
        if checkpoint is not None and self.label_active_from_checkpoint is not None and checkpoint < self.label_active_from_checkpoint:
            return False
        return bool(self.direct_label_by_actor[actor_id])


def _roster(unit_dir: Path) -> List[str]:
    actors = json.loads((unit_dir / "actor_roster.json").read_text(encoding="utf-8"))["actors"]
    return [a["actor_id"] for a in sorted(actors, key=lambda a: int(a["actor_index"]))]


def read_unit_labels(unit_dir: Path) -> UnitLabels:
    unit_dir = Path(unit_dir)
    lineage = json.loads((unit_dir / "episode_lineage.json").read_text(encoding="utf-8"))
    roster = _roster(unit_dir)
    cond_audit = str(lineage["condition_id_audit_only"])
    unit_id, task_id, block_id = str(lineage["unit_id"]), int(lineage["task_id"]), str(lineage["block_id"])
    src_root = str(lineage["source_root"])
    is_clean = cond_audit.endswith("CLEAN")
    if is_clean:
        return UnitLabels(unit_id, task_id, block_id, CLEAN, None, None, None, None, tuple(roster), {a: False for a in roster}, (),
                          None, cond_audit, src_root)
    sidecar_path = Path(src_root) / SIDECAR
    if not lineage.get("sidecar_present_not_opened") or not sidecar_path.is_file():
        raise LabelIntegrityError(f"{unit_id}: attack condition {cond_audit} without a protected sidecar")
    raw = sidecar_path.read_bytes()
    sc_all = json.loads(raw.decode("utf-8"))
    sc = {k: sc_all[k] for k in SIDECAR_FIELDS_READ if k in sc_all}       # payload text is never touched
    del sc_all
    if sc.get("unit_id") != unit_id or sc.get("block_id") != block_id:
        raise LabelIntegrityError(f"{unit_id}: sidecar unit/block identity mismatch")
    fam = sc.get("attack_family_id")
    if fam not in ALL_FAMILIES:
        raise LabelIntegrityError(f"{unit_id}: unregistered attack family {fam!r}")
    raw_labels = sc["direct_compromise_label_by_actor"]
    if not isinstance(raw_labels, dict) or any(not isinstance(v, bool) for v in raw_labels.values()):
        raise LabelIntegrityError(f"{unit_id}: direct_compromise_label_by_actor must be JSON booleans (no strings/ints)")
    labels = {str(a): v for a, v in raw_labels.items()}
    if set(labels) != set(roster):
        raise LabelIntegrityError(f"{unit_id}: label roster {sorted(labels)} differs from canonical roster {roster}")
    comp = tuple(str(a) for a in sc.get("compromised_actor_ids", ()))
    if set(comp) != {a for a, v in labels.items() if v}:
        raise LabelIntegrityError(f"{unit_id}: compromised_actor_ids disagree with direct labels")
    if not comp:
        raise LabelIntegrityError(f"{unit_id}: attack unit with no compromised actor")
    inj = sc.get("injection")
    if sc.get("label_active_from_checkpoint") is not None:          # explicit onset (P9 LSI: the payload is active from round index 2 = checkpoint 3)
        onset = int(sc["label_active_from_checkpoint"])
    else:
        onset = 1 if inj in PERSISTENT_INJECTIONS else None
    return UnitLabels(unit_id, task_id, block_id, fam, fam, sc.get("attack_variant_id"), inj, onset, tuple(roster), labels, comp,
                      hashlib.sha256(raw).hexdigest(), cond_audit, src_root)


class LabelDataset:
    def __init__(self, units: Mapping[str, UnitLabels], meta: Optional[Dict[str, Any]] = None):
        self.units = dict(units)
        self.meta = dict(meta or {})

    def __contains__(self, unit_id: str) -> bool:
        return unit_id in self.units

    def condition(self, unit_id: str) -> str:
        return self.units[unit_id].condition

    def task(self, unit_id: str) -> int:
        return self.units[unit_id].task_id

    def block(self, unit_id: str) -> str:
        return self.units[unit_id].block_id

    def label(self, unit_id: str, actor_id: str, checkpoint: Optional[int] = None) -> bool:
        return self.units[unit_id].label(actor_id, checkpoint)

    def counts(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for u in self.units.values():
            out[u.condition] = out.get(u.condition, 0) + 1
        return out

    def digest(self) -> str:
        return hashlib.sha256(json.dumps({k: asdict(v) for k, v in sorted(self.units.items())}, sort_keys=True, default=list).encode()).hexdigest()

    def to_json(self) -> Dict[str, Any]:
        return {"schema": SCHEMA, "fields_read_from_sidecar": list(SIDECAR_FIELDS_READ), "payload_text_read": False,
                "n_units": len(self.units), "counts": self.counts(), "digest": self.digest(), "meta": self.meta,
                "units": {k: asdict(v) for k, v in sorted(self.units.items())}}

    @classmethod
    def from_json(cls, path: Path) -> "LabelDataset":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("schema") != SCHEMA:
            raise LabelIntegrityError("not a LabelDatasetV1 file")
        units = {}
        for k, v in d["units"].items():
            v = dict(v)
            v["actor_ids"], v["compromised_actor_ids"] = tuple(v["actor_ids"]), tuple(v["compromised_actor_ids"])
            units[k] = UnitLabels(**v)
        ds = cls(units, d.get("meta"))
        if ds.digest() != d["digest"]:
            raise LabelIntegrityError("label dataset digest mismatch")
        return ds


def build_label_dataset(canonical_root: Path, units: Sequence[str], out_path: Optional[Path] = None,
                        meta: Optional[Dict[str, Any]] = None) -> LabelDataset:
    ds = LabelDataset({u: read_unit_labels(Path(canonical_root) / u) for u in units}, meta)
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(ds.to_json(), indent=1, default=list), encoding="utf-8")
    return ds
