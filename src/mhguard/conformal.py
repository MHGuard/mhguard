# Paper map (MH-Guard): Section 4.4, Eq. (8) -- clean-calibrated alert (conformal p-value per role, alert at alpha).
"""Role-conditioned split-conformal thresholding for unknown-K deployment
(MH-Guard-v2.1 §7.10).

Given clean calibration anomaly scores per role, compute a conformal p-value
for each test node and flag those below alpha. Under exchangeability of a clean
test node with its role's calibration set, the marginal false-flag rate is
bounded by alpha (standard split-conformal guarantee). When a role's
calibration set is smaller than `min_cal`, back off role-stage -> role-family
-> role -> global per the plan.

No torch dependency (pure numpy) so it can run in the detector-free Phase 0
contract tests and in deployment scoring alike.
"""
from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence

import numpy as np


def conformal_pvalue(
    score: float,
    calibration: Sequence[float],
) -> float:
    """Split-conformal p-value: (1 + #{cal >= score}) / (|cal| + 1).

    Higher score = more anomalous. A small p-value means the test score sits in
    the upper tail relative to clean calibration scores.
    """
    cal = np.asarray(calibration, dtype=np.float64)
    if cal.size == 0:
        return 1.0
    return float((1 + int(np.sum(cal >= score))) / (cal.size + 1))


def role_conditioned_pvalues(
    scores: Sequence[float],
    roles: Sequence[Hashable],
    calibration_by_role: Mapping[Hashable, Sequence[float]],
    *,
    min_cal: int = 30,
    global_calibration: Sequence[float] | None = None,
) -> np.ndarray:
    """Per-node conformal p-values using each node's role calibration set.

    If a role has fewer than `min_cal` clean calibration scores, fall back to
    `global_calibration` (the plan's final backoff rung; role-stage/family
    rungs are supplied by the caller by pre-merging their calibration lists).
    """
    scores = np.asarray(scores, dtype=np.float64)
    if global_calibration is None:
        global_calibration = np.concatenate(
            [np.asarray(v, dtype=np.float64) for v in calibration_by_role.values()]
        ) if calibration_by_role else np.asarray([], dtype=np.float64)
    out = np.empty(scores.shape[0], dtype=np.float64)
    for i, (s, r) in enumerate(zip(scores, roles)):
        cal = np.asarray(calibration_by_role.get(r, []), dtype=np.float64)
        if cal.size < min_cal:
            cal = np.asarray(global_calibration, dtype=np.float64)
        out[i] = conformal_pvalue(float(s), cal)
    return out


def conformal_flags(
    scores: Sequence[float],
    roles: Sequence[Hashable],
    calibration_by_role: Mapping[Hashable, Sequence[float]],
    *,
    alpha: float = 0.05,
    min_cal: int = 30,
    global_calibration: Sequence[float] | None = None,
) -> np.ndarray:
    """Boolean flags where conformal p-value <= alpha."""
    p = role_conditioned_pvalues(
        scores, roles, calibration_by_role,
        min_cal=min_cal, global_calibration=global_calibration,
    )
    return p <= alpha


def hierarchical_conformal_pvalues(
    scores: Sequence[float],
    backoff_keys: Sequence[Sequence[Hashable]],
    calibration_by_key: Mapping[Hashable, Sequence[float]],
    *,
    min_cal: int = 30,
    min_global_cal: int = 100,
    global_key: Hashable = "__global__",
) -> tuple[np.ndarray, list[tuple[Hashable, int]]]:
    """Full plan backoff ladder (v2.1 §7.10):
    role-stage -> role-family-stage -> role -> global.

    `backoff_keys[i]` is the ordered list of calibration keys to try for node
    i, most specific first, and MUST terminate in `global_key`. The first key
    with >= min_cal clean scores is used; otherwise the guaranteed global rung.

    Hardened (final-verdict §A1): raises if a path does not terminate in the
    global key or if the global calibration set is smaller than
    `min_global_cal`, so a node is never scored against an empty/degenerate
    calibration set (which would silently return p=1 for everything). Returns
    per-node (chosen_key, n_calibration) for per-rung coverage auditing.
    """
    scores = np.asarray(scores, dtype=np.float64)
    out = np.empty(scores.shape[0], dtype=np.float64)
    used: list[tuple[Hashable, int]] = []
    global_cal = np.asarray(calibration_by_key.get(global_key, []), dtype=np.float64)
    if global_cal.size < min_global_cal:
        raise ValueError(
            f"Insufficient global clean calibration: {global_cal.size} < {min_global_cal}"
        )
    for i, s in enumerate(scores):
        keys = list(backoff_keys[i])
        if not keys or keys[-1] != global_key:
            raise ValueError(f"Backoff path {i} must terminate in {global_key!r}")
        chosen = global_key
        for k in keys[:-1]:
            cal = np.asarray(calibration_by_key.get(k, []), dtype=np.float64)
            if cal.size >= min_cal:
                chosen = k
                break
        cal = np.asarray(calibration_by_key[chosen], dtype=np.float64)
        out[i] = conformal_pvalue(float(s), cal)
        used.append((chosen, int(cal.size)))
    return out, used
