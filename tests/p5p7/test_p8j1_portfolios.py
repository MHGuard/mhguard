"""numeric_portfolios.json template, validator and resolver (user ratification gate for P8.1 BASE and P8.2 portfolios)."""
from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import pytest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import driver as DR  # noqa: E402
from mhguard.p8j1 import portfolios as PF  # noqa: E402
from mhguard.p8j1 import stages as ST  # noqa: E402

ARCHS = [c.architecture_id for c in CE.all_cells()]


def filled(one_factor: bool = False):
    """A syntactically complete, RATIFIED example. Values are TEST FIXTURES ONLY, not proposals."""
    d = PF.template()
    d["profiles"] = {PF.BASE_PROFILE: {"h": 256, "z": 128, "dropout": 0.1}, "PROFILE_SMALL": {"h": 128, "z": 64, "dropout": 0.1}}
    d["base"] = {"profile": PF.BASE_PROFILE, "rank": 8, "batch": 8, "lr": 1e-3, "wd": 1e-4, "temperature": 0.1, "alpha": 0.2, "patience": 3}
    ports = []
    for k in range(12):
        e = dict(d["base"], portfolio_id=f"NP{k + 1:02d}")
        if one_factor:
            e["lr"] = 1e-3 * (1.1 + k)                         # only lr moves -> one-factor grid
        else:
            e["lr"] = [5e-4, 1e-3, 2e-3][k % 3]; e["batch"] = [4, 8, 16][k // 4]; e["temperature"] = [0.05, 0.1][k % 2]
            e["profile"] = PF.BASE_PROFILE if k % 4 else "PROFILE_SMALL"; e["rank"] = 16 if k % 2 else 8; e["alpha"] = [0.2, 0.3, 0.5][k % 3]
            e["wd"] = [1e-4, 1e-3][k % 2]; e["patience"] = [3, 4][k % 2]
        ports.append(e)
    d["portfolios"] = ports
    d["epochs_max"] = 60
    d["epoch_definition"] = {"rule": "EPISODE_PASS", "updates_per_epoch": None, "checkpoint_per_visit": "ONE_RANDOM_SCORABLE"}
    d["status"], d["ratified_by"], d["ratified_on"] = "RATIFIED", "test", "2026-09-13"
    return d


def test_template_is_refused_until_filled_and_ratified():
    t = PF.template()
    assert t["status"] == "UNRATIFIED" and len(t["portfolios"]) == 12 and all(v is None for v in t["base"].values() if v != PF.BASE_PROFILE)
    with pytest.raises(PF.PortfolioError, match="RATIFIED"):
        PF.validate(t, ARCHS)
    with pytest.raises(PF.PortfolioError):
        PF.validate(t, ARCHS, require_ratified=False)


def test_filled_example_validates_resolves_and_feeds_the_numeric_schedule():
    d = filled()
    v = PF.validate(d, ARCHS)
    assert len(v["digest"]) == 64 and v["warnings"] == [] or all("constant" in w or "equals BASE" in w for w in v["warnings"])
    r = PF.resolve(d, ARCHS[:8], n_fit_views=1000)
    base = DR.NumericConfig(**r["base"])
    assert base.h == 256 and base.z == 128 and base.eval_every == 5 and base.updates_per_epoch is None and base.origin == "BASE"
    assert base.optimizer == "AdamW" and base.scheduler == "COSINE_T_MAX_10_ETA_MIN_1E-5" and base.grad_clip_norm is None and base.warmup_epochs == 0
    for arch, lst in r["by_architecture"].items():
        assert len(lst) == 12
        for e in lst:
            n = DR.NumericConfig(**e["numeric"])
            assert n.origin == e["portfolio_id"] and n.updates_per_epoch is None
    sched = ST.numeric_schedule(ARCHS[:8], r["by_architecture"])
    assert sched["n_fits"] == 192 and sched["portfolios_ratified"] and ST.unresolved_numeric(sched) == []
    # per-architecture override replaces the list for that architecture only
    d2 = copy.deepcopy(d)
    d2["per_architecture_overrides"] = {ARCHS[0]: [dict(e, portfolio_id=f"X{k:02d}") for k, e in enumerate(d["portfolios"])]}
    r2 = PF.resolve(d2, ARCHS[:2], n_fit_views=1000)
    assert [e["portfolio_id"] for e in r2["by_architecture"][ARCHS[0]]][0] == "X00" and r2["by_architecture"][ARCHS[1]][0]["portfolio_id"] == "NP01"
    assert r2["digest"] != r["digest"]


def test_refusals_and_warnings():
    d = filled()
    d["fixed_by_document"]["rank_margin"] = 0.2
    with pytest.raises(PF.PortfolioError, match="fixed_by_document"):
        PF.validate(d, ARCHS)
    d = filled(); d["portfolios"][3]["rank"] = 12
    with pytest.raises(PF.PortfolioError, match="rank"):
        PF.validate(d, ARCHS)
    d = filled(); d["portfolios"][5] = dict(d["portfolios"][4], portfolio_id="DUP")
    with pytest.raises(PF.PortfolioError, match="identical"):
        PF.validate(d, ARCHS)
    d = filled(); d["portfolios"] = d["portfolios"][:11]
    with pytest.raises(PF.PortfolioError, match="exactly 12"):
        PF.validate(d, ARCHS)
    d = filled(); d["base"]["profile"] = "PROFILE_SMALL"
    with pytest.raises(PF.PortfolioError, match="base.profile"):
        PF.validate(d, ARCHS)
    d = filled(); d["ratified_by"] = None
    with pytest.raises(PF.PortfolioError, match="ratified_by"):
        PF.validate(d, ARCHS)
    d = filled(); d["per_architecture_overrides"] = {"NOT_AN_ARCH": d["portfolios"]}
    with pytest.raises(PF.PortfolioError, match="unknown architecture"):
        PF.validate(d, ARCHS)
    w = PF.validate(filled(one_factor=True), ARCHS)["warnings"]
    assert any("one axis" in x for x in w) and any("constant" in x for x in w)
    d = filled(); d["epoch_definition"] = {"rule": "FIXED_UPDATES_PER_EPOCH", "updates_per_epoch": 32}
    with pytest.raises(PF.PortfolioError, match="superseded"):
        PF.validate(d, ARCHS)
    d = filled(); d["epoch_definition"]["updates_per_epoch"] = 32
    with pytest.raises(PF.PortfolioError, match="derives"):
        PF.validate(d, ARCHS)
    d = filled(); d["fixed_by_document"]["monitor_set"] = "D_FIT_5_TASKS"
    with pytest.raises(PF.PortfolioError, match="fixed_by_document.monitor_set"):
        PF.validate(d, ARCHS)
    d = filled(); d["portfolios"][0]["lr"] = float("nan")
    with pytest.raises(PF.PortfolioError, match="non-finite"):
        PF.validate(d, ARCHS)
    import json as _j
    (tmp := Path(__import__("tempfile").mkdtemp()) / "nan.json").write_text('{"schema": "x", "lr": NaN}')
    with pytest.raises(PF.PortfolioError, match="refused"):
        PF.load(tmp)
    r = PF.ratify(filled() | {"status": "UNRATIFIED", "ratified_by": None, "ratified_on": None}, by="user", on="2026-09-13")
    assert r["status"] == "RATIFIED" and r["ratified_by"] == "user" and r["portfolios"] == filled()["portfolios"]
    bt = PF.baseline_template()
    with pytest.raises(PF.PortfolioError):
        PF.validate_baseline(bt, require_ratified=False)
    for fam, block in bt["families"].items():
        for k, c in enumerate(block["configs"]):
            for a in block["axes"]:
                c[a] = 0.001 * (k + 1) if a in ("lr", "wd", "temperature", "alpha", "dropout", "strength") else 8 * (k + 1)
    bt["epochs_max"] = 50; bt["status"], bt["ratified_by"], bt["ratified_on"] = "RATIFIED", "t", "2026-09-13"
    import json as _json
    real = _json.loads((Path(__file__).resolve().parents[2] / "configs/phase2/p8/baseline_numeric.DRAFT.json").read_text())
    assert PF.validate_baseline(real, require_ratified=False)["digest"] and all(len(b["configs"]) == 4 for b in real["families"].values())
    assert len(PF.validate_baseline(bt)["digest"]) == 64
