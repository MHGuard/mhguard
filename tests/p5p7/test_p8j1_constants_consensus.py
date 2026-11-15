"""Document-bound scientific constants and the consensus-split clean-FPR diagnostic (user requests 2026-09-14)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import contrasts as CT  # noqa: E402
from mhguard.p8j1 import ddev as DD  # noqa: E402
from mhguard.p8j1 import driver as DR  # noqa: E402
from mhguard.p8j1 import oof as OO  # noqa: E402
from mhguard.p8j1 import portfolios as PF  # noqa: E402
from mhguard.p8j1 import selector as SL  # noqa: E402

from .fixtures import DEFAULT_SCRIPT, RICH_SCRIPT  # noqa: E402
from .test_view_v2 import build_views  # noqa: E402

FAM = SL.FAMILIES


def test_numeric_document_constants_reach_the_driver_config():
    archs = [c.architecture_id for c in CE.all_cells()]
    v2 = PF.load(REPO / "configs/phase2/p8/numeric_portfolios.v2_20260914_superseded.json")
    with __import__("pytest").raises(PF.PortfolioError):                                 # v2's constants (0.35 / .30 PAIR / 0.5 strength) no longer match the document
        PF.resolve(dict(v2, status="RATIFIED"), archs)
    v3 = PF.load(REPO / "configs/phase2/p8/numeric_portfolios.json")                     # ratified 2026-09-14
    res = PF.resolve(v3, archs)
    assert all("corruption_definition" in w for w in res["warnings"])                 # the ratified v5 predates the V2 recipe definition key (v6 makes it explicit)
    n = DR.NumericConfig(**res["base"])
    assert n.context_group_source_fraction == 0.5 and n.group_strength_times_alpha == 1.0 and n.weak_negative_confidence == 0.5
    assert dict(n.mix_weights) == PF.FIXED_BY_DOCUMENT["mix_weights"] == {"GAUSS": 0.25, "ROLE": 0.25, "PAIR": 0.25, "CONTEXT": 0.125, "GROUP": 0.125}
    assert list(n.role_lambda) == [0.2, 0.5, 0.8] and n.rank_weight == PF.FIXED_BY_DOCUMENT["rank_weight"] == 8.7 and n.geometry_weight == PF.FIXED_BY_DOCUMENT["geometry_weight"] == 67.6   # v4 2026-09-17
    assert CE.MIX_WEIGHTS == PF.FIXED_BY_DOCUMENT["mix_weights"] and CE.WEAK_NEGATIVE_CONFIDENCE == PF.FIXED_BY_DOCUMENT["weak_negative_confidence"]
    job = DR.FitJob.__dataclass_fields__ if hasattr(DR, "FitJob") else None
    cfg = CE.cell_from_id("P8J1_R1_SET_MIX_L2_GATE", mix_weights=(("GAUSS", 0.5), ("PAIR", 0.5)))
    assert cfg.recipe_weights() == {"GAUSS": 0.5, "PAIR": 0.5}                              # the mixture comes from the config, not a module constant


def test_consensus_index_and_fpr_split(tmp_path):
    _, va, _ = build_views(tmp_path, RICH_SCRIPT, name="CA"); _, vb, _ = build_views(tmp_path, DEFAULT_SCRIPT, name="CB")
    idx = DD.consensus_index({"A": va, "B": vb})
    assert set(idx) == {"A", "B"} and all(-1.0 <= v <= 1.0 for v in idx.values())
    tags = DD.consensus_tags(idx)
    assert sum(t["high"] for t in tags.values()) >= 1 and all(t["threshold"] == tags["A"]["threshold"] for t in tags.values())
    # aggregation carries the split, contrasts report its delta
    def sel(hi, lo):
        return {"tpr": {f: 0.5 for f in FAM}, "tpr_defined": {f: True for f in FAM}, "tpr_conditional_on_scorable": {f: 0.5 for f in FAM}, "macro_ap": 0.5,
                "clean_role_macro_fpr": 0.05, "per_role_fpr": {}, "coverage_overall": 1.0, "coverage_per_family": {f: 1.0 for f in FAM},
                "clean_fpr_high_consensus": hi, "clean_fpr_low_consensus": lo, "clean_fpr_high_consensus_final_cp": hi, "clean_fpr_low_consensus_final_cp": lo}
    rows = [{"candidate_id": c, "architecture_id": c, "numeric_portfolio_id": "BASE", "replicate_id": r, "scorer_id": "KNN10", "scoring_mode": "SEM", "namespace": "P8J1",
             "selector_row": sel(h, 0.02), "latency": 0.0} for c, h in (("P8J1_R1_SET_MIX_L2_GATE", 0.10), ("P8J1_R1_SET_GAUSS_L2_GATE", 0.04)) for r in (0, 1)]
    agg = OO.aggregate_replicates(rows, required_replicates=(0, 1))
    assert {r["candidate_id"]: r["clean_fpr_high_consensus"] for r in agg} == {"P8J1_R1_SET_MIX_L2_GATE": 0.10, "P8J1_R1_SET_GAUSS_L2_GATE": 0.04}
    con = CT.c_axis_contrasts(agg)
    pair = con["pairs"][0]
    assert pair["C"] == "MIX" and abs(pair["delta_clean_fpr_high_consensus_vs_reference"] - 0.06) < 1e-9 and pair["clean_fpr_high_vs_low_consensus"]["candidate"] == (0.10, 0.02)
