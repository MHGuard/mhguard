"""Deterministic serializer for the three trace channels — contract C.5.

Rules implemented exactly as EXTERNAL_DEFENSE_MODULE_CONTRACT.md C.5.1:

* one record per line: ``json.dumps(record, sort_keys=True, ensure_ascii=True,
  separators=(",", ":"))`` followed by exactly ``\\n``;
* UTF-8 (ASCII-safe by ``ensure_ascii``), no BOM, no trailing whitespace;
* no NaN/Infinity — non-finite floats are REJECTED, never silently coerced;
* integers for counts and indices;
* the serializer stamps NO timestamp, hostname, pid, or any other
  self-generated field: output is a pure function of the input record;
* serialize -> parse -> serialize is byte-stable (Python's ``repr``-shortest
  float round trip guarantees this for finite floats).

This module imports stdlib only.
"""
from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable, List, Mapping


class SerializationError(ValueError):
    """Raised fail-closed on any record the canonical form cannot represent."""


_ALLOWED_SCALARS = (str, bool, type(None))


def _check_value(value: Any, path: str) -> None:
    """Reject anything outside the canonical JSON value set. Fail closed."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SerializationError(
                f"non-finite float at {path}: {value!r} (C.5.1 forbids NaN/Infinity)")
        return
    if isinstance(value, Mapping):
        for k in value:
            if not isinstance(k, str):
                raise SerializationError(
                    f"non-string mapping key at {path}: {k!r}")
            _check_value(value[k], f"{path}.{k}")
        return
    if isinstance(value, (list, tuple)):
        for i, item in enumerate(value):
            _check_value(item, f"{path}[{i}]")
        return
    raise SerializationError(
        f"unserializable type at {path}: {type(value).__name__}")


def canonical_json(record: Mapping[str, Any]) -> str:
    """Canonical single-line JSON for one record (no trailing newline)."""
    if not isinstance(record, Mapping):
        raise SerializationError(
            f"record must be a mapping, got {type(record).__name__}")
    _check_value(record, "$")
    return json.dumps(record, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":"), allow_nan=False)


def serialize_records(records: Iterable[Mapping[str, Any]]) -> bytes:
    """Serialize records to canonical JSONL bytes (each line ends with \\n)."""
    lines = [canonical_json(r) for r in records]
    return ("".join(line + "\n" for line in lines)).encode("utf-8")


def parse_jsonl(data: bytes) -> List[dict]:
    """Parse canonical JSONL bytes. Rejects a BOM and non-object lines."""
    if data.startswith(b"\xef\xbb\xbf"):
        raise SerializationError("BOM present (C.5.1 forbids a BOM)")
    out: List[dict] = []
    for lineno, raw in enumerate(data.split(b"\n"), start=1):
        if raw == b"":
            continue  # the final newline produces one empty trailing chunk
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SerializationError(f"line {lineno}: not valid JSON: {exc}")
        if not isinstance(obj, dict):
            raise SerializationError(
                f"line {lineno}: record is {type(obj).__name__}, not an object")
        out.append(obj)
    return out


def is_round_trip_stable(data: bytes) -> bool:
    """True iff parse->serialize reproduces the exact input bytes."""
    try:
        return serialize_records(parse_jsonl(data)) == data
    except SerializationError:
        return False


def sha256_hex(data: bytes) -> str:
    """Full-width 64-hex SHA-256 (contract C.5.2 — never truncated here)."""
    return hashlib.sha256(data).hexdigest()


def text_sha256(text: str) -> str:
    """message_sha256 per C.5.2: SHA-256 over the exact UTF-8 encoding of the
    string — no normalization, no strip, no case fold, full 64-hex width."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def derive_event_id(run_id: str, channel_name: str, sequence: int) -> str:
    """event_id per C.5.3: sha256(run_id + ":" + channel + ":" + seq)[:16]."""
    payload = f"{run_id}:{channel_name}:{sequence}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]
