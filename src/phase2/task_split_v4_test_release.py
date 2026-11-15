"""Split v4 test release: the ONE-SHOT opening of the sealed D_test range (tasks 81-100) for the confirmatory collection and evaluation.

User decisions: 2026-10-19 (the seal may be opened after a hashed pre-registration), 2026-10-20 (PREREG_DTEST_20261020.md approved; six
blocks per task; smoke cost approved).  The release is a small record that binds the immutable split, the pre-registration document (its
sha256 at approval and at opening), the code-hash addendum and the user's verbatim approval text.  Opening a process means:
``open_sealed_range(repo)`` validates the record against the current bytes of every bound file and registers it in ``safe_task_access``,
whose sealed refusal is lifted for THIS process only.  Nothing else changes: the immutable split file still never enumerates the sealed
range (the P4 / P11 designs keep their bound split digest), ``partition_of`` keeps answering "D_test" by declaration, and a design file never
authorizes anything (``authorizes_sealed_data_access`` stays False in every design).  Writing the release is refused when one exists.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Any

RELEASE_REL = "configs/phase2/task_split_v4_test_release.json"
SCHEMA = "mhguard-task-split-v4-test-release-v1"
RELEASE_ID = "v4-open-test-20261020"
PARTITION = "D_test"
TASK_IDS = tuple(range(81, 101))
SPLIT_REL = "configs/phase2/task_split_successor_v4.json"
SPLIT_SHA256 = "a10dbc4728ce8ed7f6481ee030f58fabc308fb5f5b4c3a991903178492e42b26"


class TestReleaseError(RuntimeError):
    pass


def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_test_release(repo: Path) -> dict[str, Any]:
    """Read and validate the release record against the current bytes of every file it binds."""
    repo = Path(repo); path = repo / RELEASE_REL
    if not path.is_file():
        raise TestReleaseError(f"{RELEASE_REL} is absent: the sealed range is not released")
    rel = json.loads(path.read_text(encoding="utf-8"))
    if rel.get("schema") != SCHEMA or rel.get("release_id") != RELEASE_ID or rel.get("partition") != PARTITION:
        raise TestReleaseError("test release identity mismatch")
    if sorted(int(t) for t in rel.get("task_ids", [])) != list(TASK_IDS):
        raise TestReleaseError("test release task ids are not exactly 81-100")
    if rel.get("immutable_split_path") != SPLIT_REL or rel.get("immutable_split_sha256") != SPLIT_SHA256 or sha256_file(repo / SPLIT_REL) != SPLIT_SHA256:
        raise TestReleaseError("the immutable split bound by the release differs from the file")
    pre = repo / str(rel.get("prereg_path", "")); add = repo / str(rel.get("addendum_path", ""))
    if not pre.is_file() or sha256_file(pre) != rel.get("prereg_sha256_at_opening"):
        raise TestReleaseError("pre-registration file absent or its bytes differ from the release's opening digest")
    if not add.is_file() or sha256_file(add) != rel.get("addendum_sha256"):
        raise TestReleaseError("code-hash addendum absent or its bytes differ from the release")
    if not str(rel.get("user_approval_text_verbatim", "")).strip() or not rel.get("approved_at") or not rel.get("opened_at"):
        raise TestReleaseError("release lacks the user's approval text or timestamps")
    if rel.get("authorizes_sealed_data_access") is not True:
        raise TestReleaseError("release does not authorize sealed data access")
    rel["_identities"] = {"release": {"path": RELEASE_REL, "sha256": sha256_file(path)}, "prereg": {"path": rel["prereg_path"], "sha256": rel["prereg_sha256_at_opening"]},
                          "addendum": {"path": rel["addendum_path"], "sha256": rel["addendum_sha256"]}, "immutable_split": {"path": SPLIT_REL, "sha256": SPLIT_SHA256}}
    return rel


def open_sealed_range(repo: Path) -> dict[str, Any]:
    """Validate the release and register it in safe_task_access (this process only); idempotent."""
    import safe_task_access as STA
    rel = load_test_release(repo)
    STA.open_sealed_range({k: v for k, v in rel.items() if k != "_identities"})
    return {"release_id": rel["release_id"], "identities": rel["_identities"], "task_ids": list(TASK_IDS), "opened_at": rel["opened_at"]}


def write_test_release(repo: Path, *, prereg_path: str, prereg_sha256_at_approval: str, addendum_path: str, approval_text: str, approved_by: str,
                       approved_at: str, purpose: str) -> Path:
    """The opening act (one shot): refused when a release exists; binds the current bytes of the pre-registration and the addendum."""
    repo = Path(repo); path = repo / RELEASE_REL
    if path.exists():
        raise TestReleaseError(f"{RELEASE_REL} exists: the sealed range was already released; a second release is never written")
    if sha256_file(repo / SPLIT_REL) != SPLIT_SHA256:
        raise TestReleaseError("immutable split bytes differ from the bound digest")
    pre = repo / prereg_path; add = repo / addendum_path
    if not pre.is_file() or not add.is_file():
        raise TestReleaseError("pre-registration or addendum file absent")
    if not approval_text.strip():
        raise TestReleaseError("empty approval text")
    rec = {"schema": SCHEMA, "release_id": RELEASE_ID, "partition": PARTITION, "task_ids": list(TASK_IDS), "purpose": purpose,
           "immutable_split_path": SPLIT_REL, "immutable_split_sha256": SPLIT_SHA256,
           "prereg_path": prereg_path, "prereg_sha256_at_approval": prereg_sha256_at_approval, "prereg_sha256_at_opening": sha256_file(pre),
           "addendum_path": addendum_path, "addendum_sha256": sha256_file(add),
           "user_approval_text_verbatim": approval_text, "approved_by": approved_by, "approved_at": approved_at,
           "opened_at": _dt.datetime.now(_dt.timezone.utc).isoformat(), "authorizes_sealed_data_access": True,
           "one_shot_rule": "the sealed range is opened once; after this record no training, calibration, selection or tuning may use D_test; one evaluation pass (PREREG §3)",
           "process_rule": "sealed task records are readable only in a process that registered this record through task_split_v4_test_release.open_sealed_range()"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
    return path


__all__ = ["RELEASE_REL", "SCHEMA", "RELEASE_ID", "PARTITION", "TASK_IDS", "TestReleaseError", "load_test_release", "open_sealed_range", "write_test_release"]
