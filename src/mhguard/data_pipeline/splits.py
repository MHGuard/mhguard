"""Trajectory-level split manifest under Split v4: D_fit / D_dev /
D_calibration / D_test.

Split v4 (P3-entry WP2): the INDEPENDENT unit of split assignment is the
TASK -- ``partition = f(task_id)``. Rows still carry the
``(task_instance_id, run_id)`` pair as before, but every pair of one task
inherits that task's partition; assigning two runs of one task to different
partitions is a ``SplitViolation``. No outcome, score or evaluator value is
ever a parameter here.

Legacy physical names (D_partition, D_reference, D_clean_monitor, D_preH,
reserve, D_validation, ...) are TYPED refusals (``SplitVocabularyRefused``),
never silent aliases.
"""
from __future__ import annotations

import hashlib
from typing import Dict, Iterable, Mapping, Tuple

from ._phase2_serialize_bridge import canonical_json

SPLIT_NAMES: Tuple[str, ...] = ("D_fit", "D_dev", "D_calibration", "D_test")

LEGACY_SPLIT_NAMES: Tuple[str, ...] = (
    "D_partition", "D_reference", "D_clean_monitor", "D_preH",
    "D_preH_lockbox", "reserve", "D_validation", "H-only",
    "locked-validation", "attack-calibration-only",
)

SCHEMA_VERSION = "mhguard-split-manifest-v2"


class SplitViolation(ValueError):
    """The requested split assignment is not a valid task-level split."""


class SplitVocabularyRefused(SplitViolation):
    """A legacy physical split name reached an active v4 input."""


def _refuse_legacy(name: str, where: str) -> None:
    if name in LEGACY_SPLIT_NAMES:
        raise SplitVocabularyRefused(
            f"{where}: {name!r} is a LEGACY physical split name; the active "
            f"vocabulary is exactly {SPLIT_NAMES} and silent aliasing is "
            "forbidden")


def _pair_key(pair) -> str:
    if not (isinstance(pair, (tuple, list)) and len(pair) == 2
            and all(isinstance(v, str) for v in pair)):
        raise SplitViolation(
            "the row unit is exactly (task_instance_id, run_id); "
            f"got {pair!r}, which is not a 2-tuple of strings -- a "
            "per-delivery or otherwise finer-grained assignment is refused")
    return f"{pair[0]}|{pair[1]}"


def _rank_key(data_seed: int, token: str) -> str:
    """Seeded, hashlib-based deterministic ordering (never the ``random``
    module's global state, so it never interacts with any other seeding)."""
    return hashlib.sha256(f"{data_seed}:{token}".encode("utf-8")).hexdigest()


def active_split_v4_present(repo_root=None) -> bool:
    """True only when the ACTIVE SELECTOR resolves Split v4.

    THE FILE'S EXISTENCE IS NOT ACTIVATION. An unactivated successor sitting
    in the tree -- which is exactly the state between WP2 and WP5 -- must not
    silently change what the production pipeline does. The one authority is
    ``task_split_v4_contract.resolve_active_task_split_v4``, which recomputes
    the selector, the immutable split's bytes and the activation contract and
    refuses a stale or mutated surface with a typed state.

    Under an ACTIVE Split v4 the EXACT task_id assignment is the authority and
    the fractional builder below must not be used: the exact builder lives in
    ``phase2.split_v4_pipeline_bridge.build_exact_split_manifest``."""
    return active_split_v4_resolution(repo_root).active


def active_split_v4_resolution(repo_root=None):
    """The full typed resolution, so a caller can report WHY, not just IF."""
    from pathlib import Path as _P
    import os as _os
    try:
        from phase2 import task_split_v4_contract as _TS4
    except ImportError:                                        # flat layout
        import task_split_v4_contract as _TS4                  # type: ignore
    root = _P(repo_root) if repo_root else _P(
        _os.environ.get("MHGUARD_REPO_ROOT", ".")).resolve()
    return _TS4.resolve_active_task_split_v4(root)


def build_split_manifest(task_run_pairs: Iterable[Tuple[str, str]],
                         data_seed: int, model_seed: int, corruption_seed: int,
                         fractions: Mapping[str, float],
                         *, allow_fractional_under_v4: bool = False,
                         repo_root=None) -> dict:
    for name in fractions:
        _refuse_legacy(name, "fractions")
    if active_split_v4_present(repo_root) and not allow_fractional_under_v4:
        raise SplitViolation(
            "Split v4 is present: the EXACT task_id assignment is the "
            "authority and a fractional split is refused. Use "
            "phase2.split_v4_pipeline_bridge.build_exact_split_manifest. "
            "(Historical fixtures may pass allow_fractional_under_v4=True.)")
    if set(fractions) != set(SPLIT_NAMES):
        raise SplitViolation(
            f"fractions must supply exactly {SPLIT_NAMES}, got "
            f"{sorted(fractions)}")
    total = sum(fractions.values())
    if abs(total - 1.0) > 1e-9:
        raise SplitViolation(f"fractions must sum to 1.0, got {total}")

    keyed: Dict[str, Tuple[str, str]] = {}
    for pair in task_run_pairs:
        pair_key = _pair_key(pair)
        if pair_key in keyed:
            raise SplitViolation(
                f"duplicate (task_instance_id, run_id) pair: {pair!r}")
        keyed[pair_key] = tuple(pair)

    # ---- v4: TASK-level assignment; every run inherits its task ----------
    task_ids = sorted({task for task, _run in keyed.values()})
    ordered_tasks = sorted(task_ids, key=lambda t: _rank_key(data_seed, t))
    n = len(ordered_tasks)
    names = list(SPLIT_NAMES)

    task_partition: Dict[str, str] = {}
    cursor = 0
    remaining = n
    for i, name in enumerate(names):
        if i == len(names) - 1:
            count = remaining
        else:
            count = min(round(fractions[name] * n), remaining)
        for task in ordered_tasks[cursor:cursor + count]:
            task_partition[task] = name
        cursor += count
        remaining -= count

    assignments: Dict[str, str] = {}
    splits: Dict[str, list] = {name: [] for name in SPLIT_NAMES}
    for pair_key, (task, run) in sorted(keyed.items()):
        name = task_partition[task]
        assignments[pair_key] = name
        splits[name].append([task, run])

    body = {
        "schema_version": SCHEMA_VERSION,
        "data_seed": data_seed,
        "model_seed": model_seed,
        "corruption_seed": corruption_seed,
        "fractions": dict(fractions),
        "assignments": assignments,
    }
    split_hash = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    return {**body, "splits": splits, "split_hash": split_hash}


def verify_split_manifest(manifest: Mapping) -> bool:
    """Re-verify disjointness, hash correctness, assignments/splits agreement
    and the v4 task-level invariant (partition = f(task_id))."""
    for name in manifest.get("fractions", {}):
        _refuse_legacy(name, "manifest fractions")
    for name in manifest.get("splits", {}):
        _refuse_legacy(name, "manifest splits")
    body = {key: manifest[key] for key in
           ("schema_version", "data_seed", "model_seed", "corruption_seed",
            "fractions", "assignments")}
    recomputed_hash = hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    if recomputed_hash != manifest["split_hash"]:
        raise SplitViolation("split_hash does not match the recomputed manifest body")

    seen = set()
    task_home: Dict[str, str] = {}
    for name in SPLIT_NAMES:
        for pair in manifest["splits"].get(name, []):
            pair_key = _pair_key(tuple(pair))
            if pair_key in seen:
                raise SplitViolation(
                    f"pair {pair!r} is assigned to more than one split")
            seen.add(pair_key)
            if manifest["assignments"].get(pair_key) != name:
                raise SplitViolation(f"assignments/splits disagree for {pair!r}")
            task = pair[0]
            home = task_home.setdefault(task, name)
            if home != name:
                raise SplitViolation(
                    f"task {task!r} appears in {home!r} and {name!r}; "
                    "partition = f(task_id) -- every run of one task inherits "
                    "ONE partition")
    return True


__all__ = ["SPLIT_NAMES", "LEGACY_SPLIT_NAMES", "SCHEMA_VERSION",
          "SplitViolation", "SplitVocabularyRefused",
          "active_split_v4_present", "active_split_v4_resolution",
          "build_split_manifest", "verify_split_manifest"]
