"""v5 early-stopping rule (2026-09-17): patience resets only on a >= 0.5 % improvement over the window anchor."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from mhguard.p8j1 import portfolios as PF  # noqa: E402
from mhguard.p8j1.driver import NumericConfig  # noqa: E402
from mhguard.p8j1.gs_fit import GSJob  # noqa: E402
from mhguard.p8j1.stopping import patience_update  # noqa: E402


def _run(values, min_rel, patience=6):
    best, anchor, bad = float("inf"), float("inf"), 0
    stops, ckpts = None, []
    for i, v in enumerate(values):
        best, anchor, bad, ckpt, reset = patience_update(best, anchor, bad, v, min_rel)
        if ckpt:
            ckpts.append(i)
        if bad >= patience:
            stops = i; break
    return stops, best, ckpts


def test_creeping_improvements_stop_under_v5_but_not_under_v4():
    creep = [10.0] + [10.0 * (1 - 0.0005) ** k for k in range(1, 40)]       # 0.05 % better every evaluation (the real v4 fits crept ~0.07 % per evaluation after epoch 100)
    stop_v5, best_v5, ckpts = _run(creep, 0.005)
    assert stop_v5 == 6 and len(ckpts) == 7                                 # 0.3 % cumulative over the six-evaluation window is not significant -> stop; every strict minimum still checkpointed
    stop_v4, _, _ = _run(creep, 0.0)
    assert stop_v4 is None                                                  # pre-v5 rule never stops on creeping gains
    fast = [10.0] + [10.0 * (1 - 0.0015) ** k for k in range(1, 40)]        # 0.15 % per evaluation = 0.75 % over the window: significant, training continues
    assert _run(fast, 0.005)[0] is None


def test_significant_jump_resets_and_anchor_moves():
    vals = [10.0, 9.99, 9.98, 9.97, 9.90, 9.899, 9.898, 9.897, 9.896, 9.895, 9.894]   # 9.90 is a 1.0 % jump vs anchor 10.0 -> reset at i=4; then 0.01 % creeps -> stop at i=10
    stop, best, ckpts = _run(vals, 0.005)
    assert stop == 10 and abs(best - 9.894) < 1e-12
    b, a, bad, c, r = patience_update(float("inf"), float("inf"), 0, 5.0, 0.005)
    assert (b, a, bad, c, r) == (5.0, 5.0, 0, True, True)
    assert patience_update(5.0, 5.0, 2, None, 0.005) == (5.0, 5.0, 2, False, False)


def test_rule_is_document_bound_and_reaches_both_trainers():
    v5 = PF.load(REPO / "configs/phase2/p8/numeric_portfolios.json")
    assert v5["fixed_by_document"]["min_improvement_rel"] == 0.005 == PF.FIXED_BY_DOCUMENT["min_improvement_rel"]
    assert NumericConfig.__dataclass_fields__["min_improvement_rel"].default == 0.005 and GSJob.__dataclass_fields__["min_improvement_rel"].default == 0.005
