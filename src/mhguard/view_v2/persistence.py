"""Save / reload of scorer artifacts with declared tolerances (P5/7 §3 row 5).

* score records: JSON, exact round trip (floats via Python repr);
* semantic reference: ``bank.npz`` (z rows) + ``meta.json`` (provenance, calibration raw scores) with a
  sha256 digest over both; reload must reproduce identical raw scores and p-values;
* flow reference: plain JSON with ``multi_evidence_flow.reference_digest``;
* model state: ``torch.save(state_dict)``; scores after reload must equal scores before
  (exact on the same device, ``atol`` declared for cross-device).
Nothing here promotes a pilot artifact: files are engineering outputs under a timestamped root.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch

from mhguard.data_pipeline import multi_evidence_flow as MEF

from .scoring import RefRow, ScoreRecord, SemanticReference

SAME_DEVICE_ATOL = 0.0
CROSS_DEVICE_ATOL = 1e-5


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- score records
def save_score_records(records: Sequence[ScoreRecord], path: os.PathLike | str) -> str:
    p = Path(path)
    p.write_text(json.dumps([r.__dict__ for r in records], ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return _sha(p)


def load_score_records(path: os.PathLike | str) -> List[ScoreRecord]:
    out = []
    for d in json.loads(Path(path).read_text(encoding="utf-8")):
        out.append(ScoreRecord(d["method_id"], d["component_version"], d["view_id"], d["unit_id"], d["checkpoint_index"],
                               tuple(d["actor_ids"]), tuple(d["score"]), tuple(d["scorable_mask"]), tuple(d["status"]),
                               tuple(d["reason"]), d["score_direction"], d["extra"]))
    return out


def records_equal(a: Sequence[ScoreRecord], b: Sequence[ScoreRecord], atol: float = SAME_DEVICE_ATOL) -> Dict[str, Any]:
    if len(a) != len(b):
        return {"equal": False, "reason": "length"}
    worst = 0.0
    for x, y in zip(a, b):
        if (x.view_id, x.actor_ids, x.scorable_mask, x.status, x.reason) != (y.view_id, y.actor_ids, y.scorable_mask, y.status, y.reason):
            return {"equal": False, "reason": f"structure differs for {x.view_id}"}
        for s, t in zip(x.score, y.score):
            if s is not None:
                worst = max(worst, abs(s - t))
    return {"equal": worst <= atol, "max_abs_diff": worst, "atol": atol}


# ----------------------------------------------------------------------------- semantic reference
def save_semantic_reference(ref: SemanticReference, dir_: os.PathLike | str) -> str:
    d = Path(dir_)
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "bank.npz", z=np.stack([r.z for r in ref.bank]) if ref.bank else np.zeros((0, 0)))
    meta = {"schema": "mhguard-p5p7-semantic-reference-v1", "role_support_min": ref.role_support_min, "support_min": ref.support_min,
            "bank": [{"unit_id": r.unit_id, "task_id": r.task_id, "checkpoint_index": r.checkpoint_index, "actor_id": r.actor_id, "role": r.role}
                     for r in ref.bank],
            "calibration": [{"bank_index": ref.bank.index(r), "raw": float(v)} for r, v in ref.calibration]}
    (d / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return hashlib.sha256(_sha(d / "bank.npz").encode() + _sha(d / "meta.json").encode()).hexdigest()


def load_semantic_reference(dir_: os.PathLike | str) -> SemanticReference:
    d = Path(dir_)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if meta.get("schema") != "mhguard-p5p7-semantic-reference-v1":
        raise ValueError("unknown semantic reference schema")
    z = np.load(d / "bank.npz")["z"]
    bank = [RefRow(m["unit_id"], m["task_id"], m["checkpoint_index"], m["actor_id"], m["role"], z[i]) for i, m in enumerate(meta["bank"])]
    ref = SemanticReference(bank, [(bank[c["bank_index"]], c["raw"]) for c in meta["calibration"]], meta["role_support_min"], dict(meta["support_min"]))
    return ref


# ----------------------------------------------------------------------------- flow reference
def save_flow_reference(reference: Dict[str, Any], path: os.PathLike | str) -> str:
    Path(path).write_text(json.dumps(reference, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return MEF.reference_digest(reference)


def load_flow_reference(path: os.PathLike | str, expected_digest: str) -> Dict[str, Any]:
    ref = json.loads(Path(path).read_text(encoding="utf-8"))
    if MEF.reference_digest(ref) != expected_digest:
        raise ValueError("flow reference digest mismatch after reload")
    return ref


# ----------------------------------------------------------------------------- model state
def save_model_state(model: torch.nn.Module, path: os.PathLike | str) -> str:
    torch.save(model.state_dict(), path)
    return _sha(Path(path))


def load_model_state(model: torch.nn.Module, path: os.PathLike | str) -> torch.nn.Module:
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model
