"""Opaque task identity as CONSUMED by the finalization instrument.

User ruling of 2026-08-14 on adversarial gap-audit finding **d**: ``detector_trace``
carries an OPAQUE run-local ``task_instance_id``; the real benchmark ``task_id``
remains in ``audit_trace`` and ``evaluation_truth`` ONLY. The ruling is recorded
as an APPENDED, clearly-marked PROPOSED amendment in
``docs/phase2/EXTERNAL_DEFENSE_MODULE_CONTRACT.md`` (Section H); the reviewed
line 115 is retained byte-identical.

**This module defines NO derivation, deliberately.** Deriving the opaque id is
the channel layer's job and has exactly one owner —
``src/phase2/defense/task_instance.py`` (Section 8), whose key mixes a run-local
nonce that appears in no channel, precisely because the benchmark id space is
small enough that a salted hash of the id would be brute-forceable by anyone who
also holds the salt. Two derivations would mean two "canonical" identities and a
join that silently disagrees, so the finalization instrument RECEIVES an id and
verifies only:

* its SHAPE — lowercase 16-hex, the ``event_id`` convention of contract C.5.3,
  identical to the channel layer's own predicate (a consistency fixture asserts
  the two predicates agree whenever both modules are importable);
* that no record it builds carries the real benchmark task id.
"""
from __future__ import annotations

import re
from typing import Any, Iterator, Mapping

#: Width of the opaque id in hex characters (contract C.5.3 convention).
TASK_INSTANCE_ID_HEX_WIDTH = 16

_HEX_ID_RE = re.compile(r"^[0-9a-f]{%d}$" % TASK_INSTANCE_ID_HEX_WIDTH)

#: The single owner of the derivation, named so a reader never has to guess.
DERIVATION_OWNER = "src/phase2/defense/task_instance.py (Section 8 channel layer)"

#: Channels that may hold the real benchmark task id, per the ruling.
TASK_ID_ALLOWED_CHANNELS = ("audit_trace", "evaluation_truth")


class TaskIdentityLeak(RuntimeError):
    """A record that must be opaque carries the real benchmark task id, or a
    key that would. FAIL CLOSED — never redact silently."""


def is_task_instance_id(value: Any) -> bool:
    """Shape check: lowercase 16-hex."""
    return isinstance(value, str) and bool(_HEX_ID_RE.match(value))


def _iter_items(node: Any, path: str = "$") -> Iterator[tuple[str, str, Any]]:
    if isinstance(node, Mapping):
        for k, v in node.items():
            yield from _iter_items(v, f"{path}.{k}")
    elif isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            yield from _iter_items(v, f"{path}[{i}]")
    else:
        key_name = path.rsplit(".", 1)[-1].split("[", 1)[0]
        yield path, key_name, node


def assert_task_id_opaque(record: Mapping[str, Any], *,
                          real_task_id: int | str,
                          require_instance_id: bool = True) -> None:
    """Assert a record honours the ruling.

    1. no key named ``task_id`` (or ``*_task_id`` other than
       ``task_instance_id``) appears anywhere in the record;
    2. a shape-valid ``task_instance_id`` IS present (the ruling REPLACES the
       field, it does not merely delete it);
    3. no STRING value equals ``str(real_task_id)``.

    Deliberately NOT checked: numeric equality of arbitrary integers with the
    task id. Benchmark ids are small integers (1, 7, 24) that legitimately
    collide with byte counts, round numbers and list lengths; a numeric scan
    would produce false positives, and a check that cries wolf is a check that
    gets switched off. The leak in finding **d** was a NAMED FIELD, which is
    what this catches.
    """
    found: list[str] = []
    for path, key_name, value in _iter_items(record):
        if key_name == "task_instance_id":
            found.append(str(value))
            if not is_task_instance_id(value):
                raise TaskIdentityLeak(
                    f"{path} is not a shape-valid opaque task_instance_id "
                    f"(lowercase {TASK_INSTANCE_ID_HEX_WIDTH}-hex); the "
                    f"derivation is owned by {DERIVATION_OWNER}")
        elif key_name == "task_id" or key_name.endswith("_task_id"):
            raise TaskIdentityLeak(
                f"{path}: this record must not carry the real benchmark task "
                "id; it lives in audit_trace and evaluation_truth only (user "
                "ruling 2026-08-14 on finding d)")
        elif isinstance(value, str) and value == str(real_task_id):
            raise TaskIdentityLeak(
                f"{path}: the real benchmark task id appears verbatim as a "
                "string value in a record required to be opaque")
    if require_instance_id and not found:
        raise TaskIdentityLeak(
            "record carries no task_instance_id; the ruling replaces the real "
            "task id, it does not simply delete it")
