"""Early-stopping rule (user decision 2026-09-17, numeric_portfolios v5): patience counts monitor evaluations without a
SIGNIFICANT improvement, where significant means at least ``min_improvement_rel`` (0.5 %) below the monitor value at the
last reset (the window anchor). The saved checkpoint still follows the strict minimum, so tiny improvements are kept as
weights but no longer extend training. min_improvement_rel = 0 reproduces the pre-v5 rule (any improvement resets)."""
from __future__ import annotations

from typing import Optional, Tuple


def patience_update(best: float, anchor: float, bad_evals: int, monitor: Optional[float], min_improvement_rel: float) -> Tuple[float, float, int, bool, bool]:
    """Returns (best, anchor, bad_evals, checkpoint_improved, patience_reset)."""
    if monitor is None:
        return best, anchor, bad_evals, False, False
    ckpt = monitor < best
    new_best = monitor if ckpt else best
    significant = (anchor == float("inf")) or (monitor <= anchor * (1.0 - float(min_improvement_rel)))
    if significant:
        return new_best, monitor, 0, ckpt, True
    return new_best, anchor, bad_evals + 1, ckpt, False
