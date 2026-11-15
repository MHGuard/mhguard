"""Split v4: ONE coherent content+state interface (P3-entry WP2).

Replaces the v3 dual path (state: ``task_split_active_contract``; content:
``split_successor_v3``) with a single interface. The v4 state resolver NEVER
falls back to the v3 content parser, the v3 state resolver, or any predecessor
surface: a missing v4 selector is a typed ``SPLIT_V4_NOT_ACTIVATED`` denial and
nothing else is consulted.

Vocabulary: exactly four physical partitions. Every legacy physical name is a
typed refusal (``SplitVocabularyRefused``), never a silent alias.

Sealed boundary: tasks 81-100 are D_test by RANGE DECLARATION. ``partition_of``
answers the partition NAME for them (that is the declaration), but every
content/metadata accessor in this module refuses sealed ids with
``SealedTaskAccessDenied`` before touching anything.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

SPLIT_V4_REL = "configs/phase2/task_split_successor_v4.json"
SPLIT_V4_SCHEMA = "mhguard-task-split-successor-v4"
#: WP5 writes this selector LAST in the coordinated no-run activation. Until
#: then it is ABSENT and resolution is a typed NOT_ACTIVATED denial.
TASK_SPLIT_V4_ACTIVE_SELECTOR_REL = "configs/phase2/task_split_v4_active_release.json"
SELECTOR_V4_SCHEMA = "mhguard-task-split-v4-active-release-selector-v1"
#: The v4 activation contract authored at WP5 (referenced by constant only).
SPLIT_V4_ACTIVATION_CONTRACT_REL = "configs/phase2/task_split_v4_activation_contract_v1.yaml"
ACTIVE_RESOLVER_REL = "src/phase2/task_split_v4_contract.py"
STRICT_PARSER_REL = "src/phase2/task_split_v4_contract.py"

ACTIVE_PHYSICAL_PARTITIONS: Tuple[str, ...] = ("D_fit", "D_dev", "D_calibration", "D_test")
#: Every legacy physical split name. Any appearance as an ACTIVE input is a
#: typed refusal; the strings survive only inside refusal messages/history.
LEGACY_PHYSICAL_NAMES: Tuple[str, ...] = (
    "D_partition", "D_reference", "D_clean_monitor", "D_preH", "D_preH_lockbox",
    "reserve", "D_validation", "H-only", "locked-validation", "attack-calibration-only")

SEALED_RANGE = range(81, 101)
_SALT = "mhguard-phase2-v1"


class SplitV4Error(ValueError):
    signal = "SPLIT_V4_ERROR"


class SplitVocabularyRefused(SplitV4Error):
    """A legacy physical split name reached an active v4 input."""
    signal = "LEGACY_SPLIT_NAME_REFUSED"


class SealedTaskAccessDenied(SplitV4Error):
    """A sealed task (81-100) content/metadata access was attempted."""
    signal = "SEALED_TASK_ACCESS_DENIED"


class SplitV4ContentError(SplitV4Error):
    signal = "SPLIT_V4_CONTENT_REFUSED"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_key(task_id: int) -> str:
    return hashlib.sha256((_SALT + str(int(task_id))).encode("utf-8")).hexdigest()


def refuse_legacy_name(name: str, where: str) -> None:
    if name in LEGACY_PHYSICAL_NAMES:
        raise SplitVocabularyRefused(
            f"{where}: {name!r} is a LEGACY physical split name; Split v4 has "
            f"exactly {ACTIVE_PHYSICAL_PARTITIONS} and silent aliasing is forbidden")


def assert_not_sealed_access(task_id: int, what: str) -> None:
    if int(task_id) in SEALED_RANGE:
        raise SealedTaskAccessDenied(
            f"task {task_id} is D_test (81-100, sealed): {what} access is "
            "structurally denied before any read")


# --------------------------------------------------------------------------
# Content parser (strict)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SplitV4Content:
    doc: Mapping[str, Any]
    sha256: str
    d_fit: Tuple[int, ...]
    d_dev: Tuple[int, ...]
    d_calibration: Tuple[int, ...]
    monitor_fold: Tuple[int, ...]
    purpose_tags: Mapping[str, Tuple[int, ...]]

    def partition_of(self, task_id: int) -> str:
        t = int(task_id)
        if t in SEALED_RANGE:
            return "D_test"  # range DECLARATION only; content stays sealed
        if t in self.d_fit:
            return "D_fit"
        if t in self.d_dev:
            return "D_dev"
        if t in self.d_calibration:
            return "D_calibration"
        raise SplitV4ContentError(f"task {task_id} is outside 1-100")

    def tags_of(self, task_id: int) -> Tuple[str, ...]:
        t = int(task_id)
        return tuple(tag for tag, ids in self.purpose_tags.items() if t in ids)


def load_split_v4(repo_root: Path, rel: str = SPLIT_V4_REL) -> SplitV4Content:
    path = Path(repo_root) / rel
    raw = path.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("schema") != SPLIT_V4_SCHEMA:
        raise SplitV4ContentError(f"schema {doc.get('schema')!r} != {SPLIT_V4_SCHEMA!r}")
    part = doc["partition"]
    for name in part:
        if name != "D_test":
            refuse_legacy_name(name, "split v4 partition block")
    fit = tuple(int(i) for i in part["D_fit"])
    dev = tuple(int(i) for i in part["D_dev"])
    cal = tuple(int(i) for i in part["D_calibration"])
    if set(part) != {"D_fit", "D_dev", "D_calibration", "D_test"}:
        raise SplitV4ContentError(f"partition names {sorted(part)} != the four v4 names")
    if fit != tuple(range(1, 61)):
        raise SplitV4ContentError("D_fit must be exactly tasks 1-60")
    u = sorted(fit + dev + cal)
    if u != list(range(1, 81)) or len(dev) != 15 or len(cal) != 5:
        raise SplitV4ContentError("1-80 exact-once/size invariant violated")
    if part["D_test"] != "81-100 SEALED_UNOPENED_NOT_ENUMERATED":
        raise SplitV4ContentError("D_test must be the sealed non-enumerated range declaration")
    if doc["sizes"] != {"D_fit": 60, "D_dev": 15, "D_calibration": 5, "D_test": 20, "total": 100}:
        raise SplitV4ContentError("sizes block mismatch")
    mon = tuple(int(i) for i in doc["internal_structures"]["INTERNAL_MONITOR_FOLD"]["task_ids"])
    if not set(mon) <= set(fit) or len(mon) != 5:
        raise SplitV4ContentError("monitor fold must be exactly 5 D_fit tasks")
    members = doc.get("members", {})
    for i in range(1, 81):
        rec = members.get(str(i))
        if not rec or rec.get("canonical_key_sha256") != canonical_key(i):
            raise SplitV4ContentError(f"member canonical key mismatch for task {i}")
    for i in SEALED_RANGE:
        if str(i) in members:
            raise SplitV4ContentError("sealed task enumerated in members")
    tags = {k: tuple(int(x) for x in v)
            for k, v in doc["internal_structures"]["purpose_tags"].items()}
    return SplitV4Content(doc=doc, sha256=hashlib.sha256(raw).hexdigest(),
                          d_fit=fit, d_dev=dev, d_calibration=cal,
                          monitor_fold=mon, purpose_tags=tags)


# --------------------------------------------------------------------------
# Descendant inheritance
# --------------------------------------------------------------------------

def inherit_partition(content: SplitV4Content, row: Mapping[str, Any],
                      task_id_field: str = "task_id") -> str:
    """Every descendant row (delivery, checkpoint, corruption, mask view, ...)
    inherits the partition of its parent task_id. A row carrying an explicit
    legacy split name is refused, never remapped."""
    for key in ("split", "split_name", "partition"):
        val = row.get(key)
        if isinstance(val, str):
            refuse_legacy_name(val, f"descendant row field {key!r}")
    return content.partition_of(int(row[task_id_field]))


# --------------------------------------------------------------------------
# State resolver (v4 selector; NO v3 fallback of any kind)
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class SplitV4Resolution:
    active: bool
    state: str
    signal: str
    detail: str
    content: Optional[SplitV4Content] = None
    identities: Mapping[str, Any] = field(default_factory=dict)


def resolve_active_task_split_v4(repo_root: Path) -> SplitV4Resolution:
    repo = Path(repo_root)
    sel_path = repo / TASK_SPLIT_V4_ACTIVE_SELECTOR_REL
    if not sel_path.exists():
        return SplitV4Resolution(
            active=False, state="SPLIT_V4_NOT_ACTIVATED",
            signal="SPLIT_V4_SELECTOR_ABSENT",
            detail=(f"{TASK_SPLIT_V4_ACTIVE_SELECTOR_REL} is ABSENT; Split v4 is "
                    "not activated. No predecessor resolver (v3 state or v3 "
                    "content) is consulted as a fallback; activation happens "
                    "only in the WP5 coordinated no-run activation"))
    try:
        sel = json.loads(sel_path.read_text(encoding="utf-8"))
        if sel.get("schema") != SELECTOR_V4_SCHEMA:
            raise SplitV4ContentError(f"selector schema {sel.get('schema')!r}")
        for k in ("immutable_split_path", "immutable_split_sha256",
                  "activation_contract_sha256"):
            if k not in sel:
                raise SplitV4ContentError(f"selector missing {k}")
        doc_rel = sel["immutable_split_path"]
        got = sha256_file(repo / doc_rel)
        if got != sel["immutable_split_sha256"]:
            raise SplitV4ContentError(
                f"immutable split bytes {got[:12]}... do not match the "
                "selector (stale selector)")
        contract_got = sha256_file(repo / SPLIT_V4_ACTIVATION_CONTRACT_REL)
        if contract_got != sel["activation_contract_sha256"]:
            raise SplitV4ContentError("activation contract bytes do not match the selector")
        content = load_split_v4(repo, doc_rel)
    except SplitV4Error as exc:
        return SplitV4Resolution(active=False, state="SPLIT_V4_REFUSED",
                                 signal=type(exc).signal, detail=str(exc))
    identities = {
        "selector": {"path": TASK_SPLIT_V4_ACTIVE_SELECTOR_REL,
                     "sha256": sha256_file(sel_path)},
        "immutable_split": {"path": doc_rel, "sha256": content.sha256},
        "activation_contract": {"path": SPLIT_V4_ACTIVATION_CONTRACT_REL,
                                "sha256": sel["activation_contract_sha256"]},
        "active_resolver": {"path": ACTIVE_RESOLVER_REL,
                            "sha256": sha256_file(repo / ACTIVE_RESOLVER_REL)},
        "strict_content_parser": {"path": STRICT_PARSER_REL,
                                  "sha256": sha256_file(repo / STRICT_PARSER_REL)},
    }
    return SplitV4Resolution(active=True, state="SPLIT_V4_ACTIVE",
                             signal="SPLIT_V4_ACTIVE", detail="resolved from bytes",
                             content=content, identities=identities)


__all__ = [
    "SPLIT_V4_REL", "SPLIT_V4_SCHEMA", "TASK_SPLIT_V4_ACTIVE_SELECTOR_REL",
    "SELECTOR_V4_SCHEMA", "SPLIT_V4_ACTIVATION_CONTRACT_REL",
    "ACTIVE_RESOLVER_REL", "STRICT_PARSER_REL",
    "ACTIVE_PHYSICAL_PARTITIONS", "LEGACY_PHYSICAL_NAMES", "SEALED_RANGE",
    "SplitV4Error", "SplitVocabularyRefused", "SealedTaskAccessDenied",
    "SplitV4ContentError", "SplitV4Content", "SplitV4Resolution",
    "canonical_key", "refuse_legacy_name", "assert_not_sealed_access",
    "load_split_v4", "inherit_partition", "resolve_active_task_split_v4",
]
