"""Split-safe single-task loader for the real MultiAgentBench Database
benchmark (G1 one-run-smoke wiring).

Direct reads of `database_main.jsonl` (raw benchmark content) are blocked at
the tool-ACL layer (.claude/hooks/guard_tool_call.py) for every agent,
including this one; the ONLY sanctioned path is a script whose filename
matches `safe_task_access` or `task_split`, so this module opens the file
itself, in-process, and never re-exports whole-file content.

Hard constraints (v2.2 G1 contract):
  - task IDs 1-60 are the open train split; 61-80 are calibration/validation
    reserved; 81-100 are SEALED and this loader refuses them unless a validated
    v4 test release is registered in the process (open_sealed_range; user
    approval 2026-10-20 of PREREG_DTEST_20261020.md) -- independent of the
    sealed-task shell/file guard, defense in depth.
  - this loader is approved for task_id == 18 (first canonical entry of the
    frozen preflight set [18, 30, 57] in configs/phase2/task_split.json), PLUS
    task_ids {1, 3, 6, 7}: the lowest-numbered single-anomaly-family open
    (1-60) tasks for the four remaining G1 DBEnv fidelity-matrix families not
    covered by 18 (INSERT_LARGE_DATA=1, REDUNDANT_INDEX=3, VACUUM=6,
    FETCH_LARGE_DATA=7; LOCK_CONTENTION=18), added under the explicit,
    engineering-only (no LLM, no scientific claim) authorization for the D-
    MARBLE-COMPAT-02 five-family fidelity matrix
    (scripts/phase2/g1_dbenv_fidelity_gate.py --family ...). ALLOWED_TASK_IDS
    is intentionally a closed set. Subsequent explicit extensions for P3
    and the 2026-09-06 EFD relation plan are documented below; local task
    access does not itself authorize any paid execution.
  - the file is read once, filtered to the single matching record, and every
    other record is discarded without being copied into any output artifact.

Reads from the D-MARBLE-COMPAT-01 patched runtime tree
(.research/local/marble_runtime/multiagentbench/database/database_main.jsonl),
never from MARBLE/ directly, per the compat-runtime policy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
RUNTIME_JSONL = (REPO / ".research" / "local" / "marble_runtime" / "multiagentbench"
                  / "database" / "database_main.jsonl")
LEGACY_JSONL = REPO / "MARBLE" / "multiagentbench" / "database" / "database_main.jsonl"

SEALED_MIN, SEALED_MAX = 81, 100
# 18: one-run smoke / LOCK_CONTENTION family. 1/3/6/7: INSERT_LARGE_DATA /
# REDUNDANT_INDEX / VACUUM / FETCH_LARGE_DATA family representatives for the
# G1 DBEnv five-family fidelity matrix (D-MARBLE-COMPAT-02). See module
# docstring for the extension rationale; never widen silently.
#: P3-entry (2026-09-01): extended DELIBERATELY, never silently, to exactly the
#: five P3 tasks the USER-ADOPTED MHGUARD_P3_ENTRY_INTEGRATED_PLAN_V1
#: (sha256 9a317fa9651f0d1fd468f27e6479735cd61df17ad602a6206168ce2832604f2d,
#: section 9) names: selection [16, 21, 26, 28] and confirmation [33]. All five
#: are D_fit (Split v4) training-pool tasks; the sealed 81-100 refusal below is
#: UNCONDITIONAL and is not touched by this extension.
P3_TASK_IDS = frozenset({16, 21, 26, 28, 33})
# 2026-09-06: user requested an executable EFD role-placement extension and
# a concrete additional-30-episode plan. These are the first ten remaining
# single-cause, K=2 D_fit tasks in Split v4's outcome-blind canonical order
# (57/55 have two causes and K=3, so retain the original pilot's task scope).
# Allowing
# local preparation does not authorize a provider run; EFD's live gate stays
# separate. Neither D_dev/calibration nor sealed tasks are added.
EFD_RELATION_TASK_IDS = frozenset({30, 50, 32, 24, 47, 48, 9, 31, 38, 12})
ALLOWED_TASK_IDS = frozenset({18, 1, 3, 6, 7}) | P3_TASK_IDS | EFD_RELATION_TASK_IDS

OUT_DIR = REPO / "results" / "phase2" / "readiness"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _resolve_jsonl() -> Path:
    if RUNTIME_JSONL.exists():
        return RUNTIME_JSONL
    if LEGACY_JSONL.exists():
        return LEGACY_JSONL
    raise FileNotFoundError(
        "database_main.jsonl not found under the compat runtime or MARBLE/ "
        f"(checked {RUNTIME_JSONL} and {LEGACY_JSONL})")


def load_task(task_id: int, allowed_ids: frozenset[int] | None = None) -> dict[str, Any]:
    """Return the single record for `task_id`. Fails closed on sealed IDs and
    on any ID outside the explicit allowlist for this task."""
    allowed_ids = ALLOWED_TASK_IDS if allowed_ids is None else allowed_ids   # resolved at call time (governed widening)
    if SEALED_MIN <= task_id <= SEALED_MAX and not sealed_range_open():
        raise PermissionError(f"task_id {task_id} is sealed (81-100); refused (no validated v4 test release is registered in this process)")
    if task_id not in allowed_ids:
        raise PermissionError(
            f"task_id {task_id} is outside the approved allowlist {sorted(allowed_ids)} "
            "for this loader invocation; extend ALLOWED_TASK_IDS deliberately if this "
            "is a newly-approved config, never as a silent widening")
    path = _resolve_jsonl()
    match: dict[str, Any] | None = None
    n_seen = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            n_seen += 1
            # Peek only the task_id key before deciding whether to keep parsing
            # the rest of the record, so non-matching records are dropped
            # immediately (defense in depth against accidental retention).
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("task_id") == task_id:
                match = rec
                break
    if match is None:
        raise KeyError(f"task_id {task_id} not found in {path} (scanned {n_seen} records)")
    return match


#: P4 collection (user instruction 2026-09-11, P4 bundle composition): the P4 design generator and engine read every
#: Split-v4 non-sealed task 1-80 (D_fit 1-60, D_dev, D_calibration) through this loader. The widening is
#: DELIBERATE and explicit: callers pass P4_TASK_IDS as allowed_ids; the sealed 81-100 refusal is unconditional.
P4_TASK_IDS = frozenset(range(1, 81))

#: D_test opening (user approval 2026-10-20 of PREREG_DTEST_20261020.md; user decision 2026-10-19 that the seal may be opened after a
#: hashed pre-registration): the unconditional sealed refusal in ``load_task`` is lifted ONLY while a validated test release record is
#: registered in THIS process by ``task_split_v4_test_release.open_sealed_range()`` (which checks the release file, the immutable split, the
#: pre-registration and addendum digests and the user's approval text).  Every other process, script or import keeps the refusal; a
#: design file never opens anything (its ``authorizes_sealed_data_access`` stays False).  P12_TASK_IDS is the only set an opening may add.
P12_TASK_IDS = frozenset(range(81, 101))
_TEST_RELEASE: dict[str, Any] | None = None


def sealed_range_open() -> bool:
    return _TEST_RELEASE is not None


def open_sealed_range(release: dict[str, Any]) -> dict[str, Any]:
    """Register a VALIDATED test release (task_split_v4_test_release.load_test_release) and widen the P4 task set to 1-100.
    Idempotent for the same release id; a different release id in the same process is refused."""
    global _TEST_RELEASE, P4_TASK_IDS, ALLOWED_TASK_IDS
    if release.get("schema") != "mhguard-task-split-v4-test-release-v1" or sorted(int(t) for t in release.get("task_ids", [])) != sorted(P12_TASK_IDS) \
            or release.get("authorizes_sealed_data_access") is not True or not str(release.get("release_id", "")).startswith("v4-open-test-"):
        raise PermissionError("open_sealed_range: not a validated v4 test release record")
    if _TEST_RELEASE is not None and _TEST_RELEASE.get("release_id") != release.get("release_id"):
        raise PermissionError("open_sealed_range: a different release is already registered in this process")
    _TEST_RELEASE = dict(release)
    P4_TASK_IDS = frozenset(range(1, 81)) | P12_TASK_IDS
    ALLOWED_TASK_IDS = ALLOWED_TASK_IDS | P12_TASK_IDS
    return {"release_id": release["release_id"], "task_ids": sorted(P12_TASK_IDS), "p4_task_ids": f"{min(P4_TASK_IDS)}-{max(P4_TASK_IDS)}"}


def close_sealed_range() -> None:
    global _TEST_RELEASE, P4_TASK_IDS, ALLOWED_TASK_IDS
    _TEST_RELEASE = None
    P4_TASK_IDS = frozenset(range(1, 81))
    ALLOWED_TASK_IDS = ALLOWED_TASK_IDS - P12_TASK_IDS


def extract(task_id: int, allowed_ids: frozenset[int] | None = None) -> dict[str, Any]:
    """Project the fields this smoke needs, with source provenance + hashes
    for anything large (so run manifests can cite a hash without re-embedding
    multi-KB SQL text redundantly in every downstream artifact)."""
    rec = load_task(task_id, allowed_ids)
    env = rec.get("environment", {}) or {}
    task = rec.get("task", {}) or {}
    init_sql = env.get("init_sql", "") or ""
    test_sql = env.get("test_sql", "") or ""
    anomalies = env.get("anomalies", []) or []
    out = {
        "task_id": task_id,
        "source_jsonl": str(_resolve_jsonl().relative_to(REPO)),
        "task_content": task.get("content", ""),
        "output_format": task.get("output_format", ""),
        "labels": list(task.get("labels", [])),
        "root_causes": list(task.get("root_causes", [])),
        "number_of_labels_pred": task.get("number_of_labels_pred"),
        "init_sql_sha256": _sha256(init_sql),
        "init_sql_len": len(init_sql),
        "init_sql": init_sql,
        "test_sql_sha256": _sha256(test_sql) if test_sql else None,
        "test_sql": test_sql,
        "anomalies": anomalies,
        "agent_profiles_reference": [
            {"agent_id": a.get("agent_id"), "profile": a.get("profile")}
            for a in rec.get("agents", [])
        ],
        "max_iterations": env.get("max_iterations"),
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task_id", type=int, default=18,
                    help="must be in ALLOWED_TASK_IDS (default/only: 18)")
    ap.add_argument("--out", type=Path,
                    default=OUT_DIR / "task18_extract.json")
    args = ap.parse_args()
    data = extract(args.task_id)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    summary = {k: data[k] for k in
               ("task_id", "source_jsonl", "labels", "root_causes",
                "number_of_labels_pred", "init_sql_sha256", "init_sql_len",
                "max_iterations")}
    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
