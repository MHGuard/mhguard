"""FlowCalibration (2026-09-18) must reproduce flow_p exactly: p_flow, state and rung for every query, including absent /
unavailable flow rows, missing evidence support, every calibration ladder level, ties, NaN raw values, calibration rows
whose flow state is not OK, and rows that already carry fisher_x."""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mhguard.data_pipeline import multi_evidence_flow as MEF  # noqa: E402
from mhguard.data_pipeline import session_flow as SF  # noqa: E402
from mhguard.p8j1 import oof as OO  # noqa: E402

ROLES = list(SF.ROLES)


def _flow_row(rng, role, omega, ok=True, nan=False, preset_fx=None):
    vals = rng.choice(np.linspace(0.0, 1.0, 11), size=3)
    ev = {k: {"raw": (float("nan") if nan and i == 0 else float(vals[i]))} for i, k in enumerate(MEF.EVIDENCES)}
    r = {"actor": "a", "cp": 1, "role": role, "omega": omega, "state": "OK" if ok else "FLOW_UNAVAILABLE", "evidence": ev}
    if preset_fx is not None:
        r["fisher_x"] = preset_fx
    return r


def _rows(rng, n, tasks, unit_offset=0, p_not_ok=0.1, p_absent=0.05, nan=False, omegas=(1, 2)):
    omegas = [([0.2, 0.3, 0.5] if o == 1 else [0.5, 0.25, 0.25]) for o in omegas]     # omega is a list in the real Flow rows
    out = []
    for i in range(n):
        role = str(rng.choice(ROLES)); t = int(rng.choice(tasks)); u = f"u{unit_offset + rng.integers(0, max(2, n // 6))}"
        row = {"unit_id": u, "task_id": t, "role": role, "condition": "CLEAN", "raw_sem": float(rng.random()), "actor_id": "a", "checkpoint": 1}
        if rng.random() >= p_absent:
            row["flow"] = _flow_row(rng, role, list(omegas[int(rng.integers(0, len(omegas)))]), ok=rng.random() >= p_not_ok, nan=(nan and rng.random() < 0.05),
                                    preset_fx=(3.0 if rng.random() < 0.03 else None))
        out.append(row)
    return out


@pytest.mark.parametrize("n_cal,nan", [(30, False), (400, False), (400, True), (0, False)])
def test_flow_calibration_matches_flow_p_exactly(n_cal, nan):
    rng = np.random.default_rng(n_cal + int(nan))
    cal = _rows(rng, n_cal, tasks=list(range(1, 13)), nan=nan)
    queries = _rows(rng, 120, tasks=[13, 14, 15], unit_offset=1000, nan=nan)
    fc = OO.FlowCalibration(cal, fold=None)
    n_ok = 0
    for q in queries:
        ref = OO.flow_p(q, cal, fold=None)
        got = fc.p(q)
        assert got.get("p") == ref.get("p") and got["state"] == ref["state"] and got.get("rung") == ref.get("rung"), (ref, got)
        n_ok += got["state"] == "OK"
    if n_cal >= 400:
        assert n_ok > 0                                                     # the ladder actually produced p-values in the big case


def test_flow_calibration_refuses_task_overlap_like_flow_p():
    rng = np.random.default_rng(7)
    cal = _rows(rng, 300, tasks=list(range(1, 13)))
    q = _rows(rng, 1, tasks=[5], unit_offset=99)[0]
    if q.get("flow") is None or q["flow"]["state"] != "OK":
        q["flow"] = _flow_row(rng, q["role"], 1)
    with pytest.raises(ValueError):
        OO.flow_p(q, cal, fold=None)
    with pytest.raises(ValueError):
        OO.FlowCalibration(cal, fold=None).p(q)
