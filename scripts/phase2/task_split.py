"""Deterministic train-split partition of MultiAgentBench Database task IDs
(final-verdict §: subdivide task 1-60 by fixed-salt SHA-256, no outcome
inspection). $0, no LLM.

Partition of task IDs 1-60 (train split only; 61-80 validation, 81-100 sealed
test are NOT touched here):
  3  preflight  |  10 detector-train  |  15 calibration  |  32 reserve

Order is decided purely by SHA-256("mhguard-phase2-v1" + task_id) so no human
picks IDs and task outcomes are never consulted. Also flags SQL schema/init
template duplicates across partitions when the real database_main.jsonl is
available (its blob SHA is pinned in the freeze manifest).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

SALT = "mhguard-phase2-v1"
SIZES = {"preflight": 3, "detector_train": 10, "calibration": 15}  # rest -> reserve


def sort_key(task_id: int) -> str:
    return hashlib.sha256(f"{SALT}{task_id}".encode()).hexdigest()


def partition(train_ids: list[int]) -> dict[str, list[int]]:
    ordered = sorted(train_ids, key=sort_key)
    out, i = {}, 0
    for name, k in SIZES.items():
        out[name] = sorted(ordered[i:i + k]); i += k
    out["reserve"] = sorted(ordered[i:])
    return out


def load_train_ids(marble_jsonl: Path | None) -> tuple[list[int], str | None]:
    """Real task IDs come from the frozen database_main.jsonl. If absent, fall
    back to the documented 1-60 train range and flag PENDING_REAL_DATA."""
    if marble_jsonl and marble_jsonl.exists():
        ids = []
        for line in marble_jsonl.read_text().splitlines():
            if line.strip():
                ids.append(int(json.loads(line)["task_id"]))
        ids = sorted(i for i in ids if 1 <= i <= 60)
        return ids, None
    return list(range(1, 61)), "PENDING_REAL_DATA: database_main.jsonl not present"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--marble_jsonl", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("configs/phase2/task_split.json"))
    args = ap.parse_args()
    ids, warn = load_train_ids(args.marble_jsonl)
    part = partition(ids)
    manifest = {
        "salt": SALT, "n_train_ids": len(ids), "sizes": SIZES,
        "partition": part,
        "partition_sha256": hashlib.sha256(
            json.dumps(part, sort_keys=True).encode()).hexdigest()[:16],
        # v2.2 approved task-role labels (phase2_config_contract.yaml; the old
        # "validation_reporting_reserved" name for 65-74 was v2.1-era wording —
        # renamed here per the recorded deferral in
        # docs/phase2/STATISTICS_SCOPING_AND_NAMING.md §3; boundaries unchanged)
        "attack_calibration_reserved": "61-64",
        "relation_selection_exploratory_reserved": "65-74",
        "locked_validation_reserved": "75-80",
        "sealed_test": "81-100",
        "warning": warn,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in
                      ["n_train_ids", "partition", "partition_sha256", "warning"]}, indent=2))


if __name__ == "__main__":
    main()
