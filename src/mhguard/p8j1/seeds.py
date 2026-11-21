# Paper map (MH-Guard): Appendix D, Seeds -- master seed and the derivation of every fit's random streams.
"""Deterministic seed derivation ``mhguard-p8-seed-v1`` (P8 YAML seed_policy).

seed = first 63 bits of SHA-256 over the canonical UTF-8 JSON array
[master_seed, method_or_paired_comparison_group, stage, candidate_id, replicate_id, fold_id, stream_role]
(no whitespace, ordered array; big-endian unsigned first eight bytes with the high bit cleared).
Every realized seed is recorded before launch; predecessor example seeds are never adopted.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Sequence

MASTER_SEED = 20260903
RULE_VERSION = "mhguard-p8-seed-v1"
STAGES = ("P8_1_CORE", "P8_2_NUMERIC", "P8_3_SEED", "P8_4_REFIT", "ABLATION", "BASELINE")
REPLICATES = (0, 1, 2, 3, 4)
CORE_AND_NUMERIC_REPLICATES = (0, 1)
SEED_EXPANSION_REPLICATES = (2, 3, 4)
DEPLOYMENT_REPLICATE = 0
STREAM_ROLES = ("fold_assignment", "model_initialization", "synthetic_corruption", "batching", "monitor_set", "bootstrap",
                "geometry_reference", "mechanism_probe_assignment", "g_role_confusion_surrogate_assignment")


def derive_seed(master_seed: int, group: str, stage: str, candidate_id: str, replicate_id: int, fold_id: Any, stream_role: str) -> int:
    if stream_role not in STREAM_ROLES:
        raise ValueError(f"unknown stream role {stream_role}")
    arr = [master_seed, group, stage, candidate_id, replicate_id, fold_id, stream_role]
    blob = json.dumps(arr, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    digest = hashlib.sha256(blob).digest()[:8]
    return int.from_bytes(digest, "big") & ((1 << 63) - 1)


def seed_bundle(group: str, stage: str, candidate_id: str, replicate_id: int, fold_id: Any = None,
                roles: Sequence[str] = ("model_initialization", "synthetic_corruption", "batching", "monitor_set"),
                master_seed: int = MASTER_SEED) -> Dict[str, int]:
    return {r: derive_seed(master_seed, group, stage, candidate_id, replicate_id, fold_id, r) for r in roles}
