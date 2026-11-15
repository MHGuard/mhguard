"""SemanticCalibration (2026-09-18) must reproduce semantic_p exactly: same p (ties included), state, rung and support,
under every support-minimum setting, for float32 scores with duplicates, missing scores, roles absent from the calibration
and NaN calibration values."""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mhguard.data_pipeline import session_flow as SF  # noqa: E402
from mhguard.p8j1 import oof as OO  # noqa: E402


def _rows(rng, n, roles, tasks, nan_share=0.0, none_share=0.05):
    out = []
    vals = rng.choice(np.linspace(-1, 2, 37).astype(np.float32), size=n)          # many ties
    for i in range(n):
        v = None if rng.random() < none_share else (float("nan") if rng.random() < nan_share else float(vals[i]))
        out.append({"unit_id": f"u{rng.integers(0, 40)}", "task_id": int(rng.choice(tasks)), "role": str(rng.choice(roles)), "condition": "CLEAN", "raw_sem": v,
                    "sem_reason": "NO_SCORE"})
    return out


def test_semantic_calibration_matches_semantic_p_exactly():
    rng = np.random.default_rng(0)
    roles = list(SF.FAMILIES)
    for support_min in (None, {"score_rows": 5, "episodes": 2, "tasks": 1}, {"score_rows": 10 ** 6, "episodes": 1, "tasks": 1}):
        for nan_share in (0.0, 0.02):
            cal = _rows(rng, 600, roles, list(range(1, 13)), nan_share=nan_share)
            queries = _rows(rng, 300, roles + [roles[0]], [13, 14, 15], nan_share=0.0)
            queries[0]["role"] = roles[0]; cal_no_role = [r for r in cal if r["role"] != roles[-1]]   # a role absent from the calibration
            for cal_rows in (cal, cal_no_role, []):
                calib = OO.SemanticCalibration(cal_rows, support_min)
                for q in queries:
                    ref = OO.semantic_p(q, cal_rows, support_min)
                    got = calib.p(q)
                    assert got == ref, (support_min, nan_share, q["raw_sem"], ref, got)
