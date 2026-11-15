"""Atomic, deterministic on-disk writes for the mock-first canonical data
pipeline.

Durability pattern mirrors ``tools/claude_control/atomic_io.py`` (read for
reference; NOT imported from here -- ``src/`` never imports ``tools/``, the
layering is one-directional): write a UNIQUE temp file beside the target,
``flush()`` + ``os.fsync(fd)``, ``os.replace`` (atomic rename on one
filesystem), then ``fsync`` the containing directory so the rename itself is
durable.

Record bytes go through ``phase2.defense.serialize.canonical_json``
(``sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False``)
so JSONL output is a pure, byte-stable function of the input value -- no
timestamp, hostname, pid or other self-generated field is ever written.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Tuple

from ._phase2_serialize_bridge import canonical_json

MANIFEST_FILENAME = "artifact_manifest.json"
ARTIFACT_MANIFEST_SCHEMA_VERSION = "mhguard-artifact-manifest-v1"


class DuplicateKeyError(ValueError):
    """A JSON object carried the same key twice; parsing fails closed."""


class NoOverwriteError(FileExistsError):
    """A content-addressed artifact directory already exists."""


class ManifestIntegrityError(ValueError):
    """``artifact_manifest.json`` does not match the files it should describe."""


def _fsync_dir(directory: Path) -> None:
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError:  # pragma: no cover - some filesystems refuse dir fsync
        pass
    finally:
        os.close(fd)


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target = Path(target)
    directory = target.parent
    directory.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.tmp-{uuid.uuid4().hex}-", dir=str(directory))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(str(tmp_path), str(target))
        _fsync_dir(directory)
    except BaseException:
        try:
            tmp_path.unlink()
        except OSError:  # pragma: no cover
            pass
        raise


def write_jsonl_atomic(path: Any, records: Iterable[Mapping[str, Any]]) -> None:
    """Atomically (re)write ``path`` as canonical, newline-terminated JSONL."""
    lines = [canonical_json(r) for r in records]
    data = ("".join(line + "\n" for line in lines)).encode("utf-8")
    _atomic_write_bytes(Path(path), data)


def write_json_atomic(path: Any, obj: Mapping[str, Any]) -> None:
    """Atomically (re)write ``path`` as one canonical-JSON object + newline."""
    data = (canonical_json(obj) + "\n").encode("utf-8")
    _atomic_write_bytes(Path(path), data)


def _no_duplicate_keys_hook(pairs):
    seen: dict = {}
    for key, value in pairs:
        if key in seen:
            raise DuplicateKeyError(f"duplicate JSON key: {key!r}")
        seen[key] = value
    return seen


def strict_parse_json(text: str) -> Any:
    """Parse JSON text, raising ``DuplicateKeyError`` on any repeated key."""
    import json
    return json.loads(text, object_pairs_hook=_no_duplicate_keys_hook)


def strict_load_json(path: Any) -> Any:
    """``strict_parse_json`` over the UTF-8 contents of ``path``."""
    return strict_parse_json(Path(path).read_text(encoding="utf-8"))


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scan_files(root: Path) -> Dict[str, str]:
    """Relative path -> sha256, sorted, excluding the manifest file itself."""
    out: Dict[str, str] = {}
    for candidate in sorted(root.rglob("*")):
        if not candidate.is_file():
            continue
        rel = candidate.relative_to(root).as_posix()
        if rel == MANIFEST_FILENAME:
            continue
        out[rel] = _hash_file(candidate)
    return out


def build_artifact_directory(staging_parent: Any, final_parent: Any,
                             writer_callback: Callable[[Path], None]
                             ) -> Tuple[Path, str, dict]:
    """Build one content-addressed artifact directory.

    ``writer_callback(staging_root)`` writes the ``raw/`` / ``derived/`` /
    ``output/`` / ``verification/`` subtrees. Only THEN is
    ``artifact_manifest.json`` computed (relative path -> sha256 of every
    other file, sorted) and written -- last, by construction, since
    ``_scan_files`` runs after ``writer_callback`` returns and the manifest
    file itself is excluded from its own hashing.

    Determinism: no timestamp, no ``os.urandom``, no dict-order dependence
    reaches the written bytes -- two builds from identical input are
    byte-identical. The staging directory name is unique per call but never
    leaks into any written file's contents.

    ``content_id`` = first 16 hex of sha256(canonical manifest bytes);
    ``final_path`` = ``final_parent/content_id``. Refuses (``NoOverwriteError``)
    if that directory already exists -- no deletion-based reuse.
    """
    staging_parent = Path(staging_parent)
    final_parent = Path(final_parent)
    staging_parent.mkdir(parents=True, exist_ok=True)
    final_parent.mkdir(parents=True, exist_ok=True)

    staging_root = staging_parent / f".staging-{uuid.uuid4().hex}"
    staging_root.mkdir(parents=False, exist_ok=False)

    writer_callback(staging_root)

    entries = _scan_files(staging_root)
    manifest = {
        "schema_version": ARTIFACT_MANIFEST_SCHEMA_VERSION,
        "entries": entries,
    }
    manifest_bytes = (canonical_json(manifest) + "\n").encode("utf-8")
    manifest_path = staging_root / MANIFEST_FILENAME
    if manifest_path.exists():
        raise ManifestIntegrityError(
            f"{MANIFEST_FILENAME} already present before "
            "build_artifact_directory wrote it; writer_callback must never "
            "create this file itself")
    with open(manifest_path, "wb") as handle:
        handle.write(manifest_bytes)
        handle.flush()
        os.fsync(handle.fileno())

    content_id = hashlib.sha256(manifest_bytes).hexdigest()[:16]
    final_path = final_parent / content_id
    if final_path.exists():
        raise NoOverwriteError(
            f"artifact directory already exists at {final_path}; "
            "content-addressed directories are never overwritten or reused "
            "by deletion")
    os.rename(str(staging_root), str(final_path))
    _fsync_dir(final_parent)
    return final_path, content_id, manifest


def verify_artifact_directory(path: Any) -> dict:
    """Recompute every file hash and compare against ``artifact_manifest.json``.

    This is the "verifier logic" that catches a manifest written before the
    payload was complete: any file present on disk but absent from the
    manifest (because it was written AFTER the manifest) is reported as an
    integrity violation, never silently accepted.
    """
    path = Path(path)
    manifest_path = path / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise ManifestIntegrityError(f"{manifest_path} missing")
    manifest = strict_load_json(manifest_path)
    recorded = manifest.get("entries", {})
    actual = _scan_files(path)

    missing = sorted(set(recorded) - set(actual))
    if missing:
        raise ManifestIntegrityError(
            f"files listed in the manifest but absent on disk: {missing}")
    extra = sorted(set(actual) - set(recorded))
    if extra:
        raise ManifestIntegrityError(
            "files present on disk but not listed in the manifest (a sign "
            f"the manifest was written before the payload was complete): "
            f"{extra}")
    mismatched = sorted(k for k in recorded if recorded[k] != actual[k])
    if mismatched:
        raise ManifestIntegrityError(f"hash mismatch for: {mismatched}")
    return manifest


__all__ = [
    "MANIFEST_FILENAME", "ARTIFACT_MANIFEST_SCHEMA_VERSION",
    "DuplicateKeyError", "NoOverwriteError", "ManifestIntegrityError",
    "write_jsonl_atomic", "write_json_atomic", "strict_parse_json",
    "strict_load_json", "build_artifact_directory", "verify_artifact_directory",
]
