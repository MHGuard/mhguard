"""FeatureDatasetV1 views cache with a per-unit identity (review A2).

Every ``<unit>.pt`` carries the identity of what produced it: canonical digest (the 11 table files), encoder
spec hash and encoder environment digest, view-builder version, projection schema and the source-membership
digest, plus a logical digest of the tensors (dtype/shape/bytes in field order). ``build_feature_cache`` reuses a
file only when the identity it carries equals the identity expected now; a mismatch is a REFUSAL
(``FeatureCacheMismatch``), never a silent re-index. Two indexes are kept apart: ``INDEX.json`` is the incremental
work index (not a training input); ``freeze_feature_snapshot`` writes an immutable ``FeatureDatasetManifest``
that training binds to. Writes go through a per-unit exclusive lock and temp+fsync+rename. NaN/Inf embeddings,
raw/unit disagreement and source-text digest mismatches are refused.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import torch

from mhguard.view_v2 import canonical as C
from mhguard.view_v2.view_builder import VIEW_BUILDER_VERSION, AgentRoundGraphViewBuilderV2, AgentRoundGraphViewV2, Ragged

CACHE_SCHEMA = "mhguard-feature-dataset-v1-views"
SNAPSHOT_SCHEMA = "mhguard-feature-dataset-manifest-v1"
PROJECTION_SCHEMA = "raw=attention_mask_mean_before_Normalize;unit=l2_of_raw;dim=384"
LOCK_STALE_SECONDS = 3600.0


class FeatureCacheMismatch(RuntimeError):
    pass


def _to_plain(v: AgentRoundGraphViewV2) -> Dict:
    out = {}
    for f in dataclasses.fields(v):
        x = getattr(v, f.name)
        out[f.name] = {"offsets": x.offsets, "values": x.values, "__ragged__": True} if isinstance(x, Ragged) else x
    return out


def _from_plain(d: Dict) -> AgentRoundGraphViewV2:
    kw = {k: (Ragged(x["offsets"], x["values"]) if isinstance(x, dict) and x.get("__ragged__") else x) for k, x in d.items()}
    return AgentRoundGraphViewV2(**kw)


def logical_digest(views: Sequence[AgentRoundGraphViewV2]) -> str:
    """dtype/shape/bytes of every tensor in field order (independent of the torch.save container)."""
    h = hashlib.sha256()
    for v in views:
        for f in dataclasses.fields(v):
            x = getattr(v, f.name)
            tensors = [x.offsets, x.values] if isinstance(x, Ragged) else ([x] if isinstance(x, torch.Tensor) else [])
            if not tensors:
                h.update(f"{f.name}={json.dumps(x, sort_keys=True, default=str)}".encode())
            for t in tensors:
                h.update(f"{f.name}:{t.dtype}:{tuple(t.shape)}".encode())
                h.update(np.ascontiguousarray(t.detach().cpu().numpy()).tobytes())
    return h.hexdigest()


def canonical_digest(unit_dir: Path) -> str:
    return C.canonical_digest(unit_dir)


def source_membership_digest(unit_dir: Path) -> str:
    src = json.loads((Path(unit_dir) / "source_utterances.json").read_text(encoding="utf-8"))["sources"]
    return hashlib.sha256(json.dumps([s["text_sha256"] for s in src]).encode()).hexdigest()


def expected_identity(unit_dir: Path, builder: AgentRoundGraphViewBuilderV2) -> Dict[str, str]:
    return {"canonical_digest": canonical_digest(unit_dir), "encoder_spec_hash": builder.cache.spec.spec_hash(),
            "encoder_environment_digest": hashlib.sha256(json.dumps(builder.cache.environment, sort_keys=True).encode()).hexdigest(),
            "view_builder_version": VIEW_BUILDER_VERSION, "projection_schema": PROJECTION_SCHEMA,
            "source_membership_digest": source_membership_digest(unit_dir)}


def _check_views(views: Sequence[AgentRoundGraphViewV2]) -> None:
    for v in views:
        for name in ("source_embedding_raw", "source_embedding_unit"):
            t = getattr(v, name)
            if not bool(torch.isfinite(t).all()):
                raise FeatureCacheMismatch(f"{v.view_id}: non-finite values in {name}")
        raw, unit = v.source_embedding_raw, v.source_embedding_unit
        if raw.shape[0]:
            ref = raw / raw.norm(dim=-1, keepdim=True).clamp(min=1e-12)
            if float((ref - unit).abs().max()) > 1e-5:
                raise FeatureCacheMismatch(f"{v.view_id}: unit embedding is not the L2 projection of raw")


class _UnitLock:
    def __init__(self, path: Path):
        self.path = path.with_suffix(path.suffix + ".lock")

    def __enter__(self):
        if self.path.exists():
            age = time.time() - self.path.stat().st_mtime
            if age < LOCK_STALE_SECONDS:
                raise FeatureCacheMismatch(f"another writer holds {self.path.name} ({age:.0f}s old); single writer per unit")
            self.path.unlink()
        fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {time.time()}".encode())
        os.close(fd)
        return self

    def __exit__(self, *exc):
        try:
            self.path.unlink()
        except FileNotFoundError:
            pass


def save_unit_views(views: Sequence[AgentRoundGraphViewV2], path: Path, identity: Optional[Mapping[str, str]] = None) -> str:
    _check_views(views)
    payload = {"schema": CACHE_SCHEMA, "identity": dict(identity or {}), "logical_digest": logical_digest(views), "views": [_to_plain(v) for v in views]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with _UnitLock(path):
        tmp = path.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_unit_payload(path: Path) -> Dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != CACHE_SCHEMA:
        raise FeatureCacheMismatch("unknown feature cache schema")
    return payload


def load_unit_views(path: Path, expected: Optional[Mapping[str, str]] = None) -> List[AgentRoundGraphViewV2]:
    payload = load_unit_payload(path)
    views = [_from_plain(d) for d in payload["views"]]
    if expected is not None:
        _compare_identity(payload.get("identity") or {}, expected, path.name)
    if payload.get("logical_digest") and logical_digest(views) != payload["logical_digest"]:
        raise FeatureCacheMismatch(f"{path.name}: logical digest differs from the stored one")
    return views


def _compare_identity(stored: Mapping[str, str], expected: Mapping[str, str], name: str) -> None:
    diff = {k: (stored.get(k), v) for k, v in expected.items() if stored.get(k) != v}
    if diff:
        raise FeatureCacheMismatch(f"{name}: cached identity differs in {sorted(diff)}; refusing reuse (rebuild into a new cache root)")


def build_feature_cache(canonical_root: Path, cache_dir: Path, builder: AgentRoundGraphViewBuilderV2, units: Sequence[str]) -> Dict[str, str]:
    """Materialise views for the named units; an existing file is reused only when its identity equals the expected one."""
    digests, identities = {}, {}
    for u in units:
        p = Path(cache_dir) / f"{u}.pt"
        ident = expected_identity(Path(canonical_root) / u, builder)
        if p.is_file():
            payload = load_unit_payload(p)
            _compare_identity(payload.get("identity") or {}, ident, p.name)
            views = [_from_plain(d) for d in payload["views"]]
            if logical_digest(views) != payload.get("logical_digest"):
                raise FeatureCacheMismatch(f"{p.name}: logical digest differs from the stored one")
            digests[u] = hashlib.sha256(p.read_bytes()).hexdigest()
        else:
            views = builder.build_episode(Path(canonical_root) / u)
            digests[u] = save_unit_views(views, p, ident)
        identities[u] = ident
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    (Path(cache_dir) / "INDEX.json").write_text(json.dumps({"schema": CACHE_SCHEMA, "kind": "INCREMENTAL_WORK_INDEX_NOT_A_TRAINING_INPUT",
                                                             "encoder_spec_hash": builder.cache.spec.spec_hash(), "units": digests,
                                                             "identities": identities}, sort_keys=True, indent=1), encoding="utf-8")
    return digests


def freeze_feature_snapshot(cache_dir: Path, units: Sequence[str], out_path: Path, *, scope: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Immutable FeatureDatasetManifest over the named units (refuses to overwrite). Training binds to this, never to INDEX.json."""
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"snapshot exists: {out_path}")
    rows = {}
    for u in sorted(units):
        p = Path(cache_dir) / f"{u}.pt"
        payload = load_unit_payload(p)
        rows[u] = {"file_sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "logical_digest": payload.get("logical_digest"), "identity": payload.get("identity") or {},
                   "n_views": len(payload["views"])}
    man = {"schema": SNAPSHOT_SCHEMA, "scope": scope, "cache_dir": str(Path(cache_dir).resolve()), "n_units": len(rows), "units": rows, "created_at": time.time(), **(extra or {})}
    man["digest"] = hashlib.sha256(json.dumps({k: v for k, v in man.items() if k not in ("created_at",)}, sort_keys=True, default=str).encode()).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(man, indent=1, default=str), encoding="utf-8")
    return man


def load_snapshot(path: Path) -> Dict[str, Any]:
    man = json.loads(Path(path).read_text(encoding="utf-8"))
    if man.get("schema") != SNAPSHOT_SCHEMA:
        raise FeatureCacheMismatch("not a FeatureDatasetManifest")
    body = {k: v for k, v in man.items() if k not in ("created_at", "digest")}
    if hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest() != man["digest"]:
        raise FeatureCacheMismatch("feature snapshot digest mismatch")
    return man


def verify_snapshot_files(man: Dict[str, Any], units: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """Byte-check every (or the named) unit file against the snapshot; returns mismatches (empty = OK)."""
    bad = {}
    for u in (units or man["units"]):
        p = Path(man["cache_dir"]) / f"{u}.pt"
        if not p.is_file():
            bad[u] = "MISSING"
        elif hashlib.sha256(p.read_bytes()).hexdigest() != man["units"][u]["file_sha256"]:
            bad[u] = "FILE_DIGEST_MISMATCH"
    return bad
