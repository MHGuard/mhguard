"""Full-cardinality selection through the real stage CLI (review 2026-09-14, regression item 6): synthetic evaluator rows
of the registered size are written where `run_p8_stage.py` reads them, and `select` / `next` run without any
engineering flag: 96 architectures x 2 seeds -> 8 retained -> 192 numeric fits -> 6 finalists -> 18 seed fits -> terminal
winner -> applicable ablations; comparators 5 families x 4 configs x 3 seeds -> selected configs -> 10 expansion fits ->
five-seed table lines. No model is trained."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts/p8"))

from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import portfolios as PF  # noqa: E402
from mhguard.p8j1 import selector as SL  # noqa: E402
import run_p8_stage as R  # noqa: E402

FAM = SL.FAMILIES


def _row(cid, pid, reps, j_seed, ns="P8J1", sid="KNN10", mode="SEM", fpr=0.03):
    base = 0.55 + 0.35 * ((j_seed * 7919) % 97) / 97.0
    tpr = [min(0.99, base + 0.02 * k) for k in range(4)]
    return {"candidate_id": cid, "architecture_id": cid.split("|EXT:")[0], "numeric_portfolio_id": pid, "scorer_id": sid, "scoring_mode": mode,
            "n_replicates": len(reps), "replicate_ids": list(reps), "replicates_complete": True, "pending_reason": None, "technically_excluded_replicates": [],
            "tpr": {f: t for f, t in zip(FAM, tpr)}, "tpr_defined": {f: True for f in FAM}, "macro_ap": 0.5 + base / 4, "clean_role_macro_fpr": fpr,
            "per_role_fpr": {"INSERT": (fpr, True)}, "coverage_overall": 1.0, "coverage_per_family": {f: 1.0 for f in FAM},
            "seed_dispersion": 0.01, "latency": 0.1, "namespace": ns}


def _write_rows(root, stage, rows):
    d = root / "stages" / stage; d.mkdir(parents=True, exist_ok=True)
    (d / "SELECTOR_ROWS.json").write_text(json.dumps(rows))


def test_full_cardinality_selection_through_stage_cli(tmp_path):
    root = tmp_path / "p8"; root.mkdir()
    numeric = REPO / "configs/phase2/p8/numeric_portfolios.json"
    bdoc = PF.load(REPO / "configs/phase2/p8/baseline_numeric.PROPOSED_V2.json"); bdoc = dict(bdoc, status="RATIFIED", ratified_by="TEST_FIXTURE", ratified_on="2026-09-14")
    bpath = tmp_path / "baseline_numeric.TESTFIXTURE.json"; bpath.write_text(json.dumps(bdoc))
    (root / "P8_PREPARE.json").write_text(json.dumps({"schema": "mhguard-p8-prepare-v1", "numeric_path": str(numeric), "baseline_numeric_path": str(bpath), "device": "cpu"}))
    archs = [c.architecture_id for c in CE.all_cells()]
    assert len(archs) == 96
    # ---- P8.1: 96 x (2 scorers) rows, two seeds each, all eligible
    rows = [_row(a, "BASE", [0, 1], i * 2 + s, sid=sid) for i, a in enumerate(archs) for s, sid in enumerate(("KNN10", "CENTROID_UNIT_MEAN"))]
    _write_rows(root, "P8_1_CORE", rows)
    assert R.main(["select", "--root", str(root), "--stage", "P8_1_CORE"]) == 0
    sel1 = json.loads((root / "stages/P8_1_CORE/SELECTION.json").read_text())
    assert sel1["outcome"] == "RETAINED" and len(sel1["retained"]) == 8 and len(set(sel1["retained"])) == 8
    assert R.main(["next", "--root", str(root), "--after", "P8_1_CORE"]) == 0
    s2 = json.loads((root / "P8_2_NUMERIC_schedule.json").read_text())
    assert s2["n_fits"] == 192 and {r["candidate_id"] for r in s2["fits"]} == set(sel1["retained"])
    # ---- P8.2: 8 x 12 x 2 seeds
    rows = [_row(r["candidate_id"], r["numeric_portfolio_id"], [0, 1], hash((r["candidate_id"], r["numeric_portfolio_id"])) % 1000) for r in s2["fits"] if r["replicate_id"] == 0]
    _write_rows(root, "P8_2_NUMERIC", rows)
    assert R.main(["select", "--root", str(root), "--stage", "P8_2_NUMERIC"]) == 0
    sel2 = json.loads((root / "stages/P8_2_NUMERIC/SELECTION.json").read_text())
    assert sel2["outcome"] == "SELECTED" and len(sel2["finalists"]) == 6 and sel2["unique_training_configurations"] == 6
    assert R.main(["next", "--root", str(root), "--after", "P8_2_NUMERIC"]) == 0
    s3 = json.loads((root / "P8_3_SEED_schedule.json").read_text())
    assert s3["n_fits"] == 18 and {r["replicate_id"] for r in s3["fits"]} == {2, 3, 4}
    # ---- P8.3: the six finalists with five replicates -> terminal
    fin = {(r["candidate_id"], r["numeric_portfolio_id"]) for r in s3["fits"]}
    rows = [_row(c, p, [0, 1, 2, 3, 4], hash((c, p)) % 1000) for c, p in sorted(fin)]
    _write_rows(root, "P8_3_SEED", rows)
    assert R.main(["select", "--root", str(root), "--stage", "P8_3_SEED"]) == 0
    sel3 = json.loads((root / "stages/P8_3_SEED/SELECTION.json").read_text())
    assert sel3["scientific_outcome"] == "SELECTED" and sel3["selected_configuration"]["five_seed_replicate_ids"] == [0, 1, 2, 3, 4]
    assert R.main(["next", "--root", str(root), "--after", "P8_3_SEED"]) == 0
    sa = json.loads((root / "ABLATION_schedule.json").read_text())
    cfg = CE.cell_from_id(sel3["selected_configuration"]["candidate_id"])
    from mhguard.p8j1 import ablations as AB
    n_app = sum(v["applicable"] for v in AB.applicability(cfg).values())
    assert sa["n_fits"] == 5 * n_app and len(sa["not_applicable"]) == 8 - n_app
    # ---- pending: a seed missing from one finalist keeps the terminal step PENDING (nothing is forced)
    rows_p = copy.deepcopy(rows); rows_p[0]["replicate_ids"] = [0, 1, 2, 3]; rows_p[0]["replicates_complete"] = False; rows_p[0]["pending_reason"] = "missing [4]"
    _write_rows(root, "P8_3_SEED", rows_p)
    R.main(["select", "--root", str(root), "--stage", "P8_3_SEED"])
    assert json.loads((root / "stages/P8_3_SEED/SELECTION.json").read_text())["scientific_outcome"] == "PENDING"
    # ---- comparators: 5 families x 4 configs x 3 seeds -> one selected config per family -> 10 expansion fits
    assert R.main(["next", "--root", str(root), "--baselines"]) == 0
    sb = json.loads((root / "BASELINE_schedule.json").read_text()); assert sb["n_fits"] == 60
    cfgs = sorted({(r["candidate_id"], r["numeric_portfolio_id"]) for r in sb["fits"]})
    brows = [_row(c, p, [0, 1, 2], hash((c, p)) % 1000, ns="COMPARATOR", sid=("BG_EQ7_CONTEXTUAL" if c == "NATIVE_BLINDGUARD" else "KNN10")) for c, p in cfgs]
    brows[0] = dict(brows[0], clean_role_macro_fpr=0.4, per_role_fpr={"INSERT": (0.4, True)})           # one high-FPR configuration must lose regardless of J
    brows[0]["tpr"] = {f: 0.99 for f in FAM}
    _write_rows(root, "BASELINE", brows)
    assert R.main(["select", "--root", str(root), "--stage", "BASELINE"]) == 0
    selb = json.loads((root / "stages/BASELINE/SELECTION.json").read_text())
    assert selb["outcome"] == "SELECTED" and len(selb["best_config_by_family"]) == 5 and selb["no_eligible_families"] == []
    assert (brows[0]["candidate_id"], brows[0]["numeric_portfolio_id"]) not in {(f, b["config_id"]) for f, b in selb["best_config_by_family"].items()}
    assert R.main(["next", "--root", str(root), "--after", "BASELINE"]) == 0
    ss = json.loads((root / "BASELINE_SEED_schedule.json").read_text())
    assert ss["n_fits"] == 10 and {r["replicate_id"] for r in ss["fits"]} == {3, 4}
    erows = [_row(f, b["config_id"], [0, 1, 2, 3, 4], 5, ns="COMPARATOR") for f, b in selb["best_config_by_family"].items()]
    _write_rows(root, "BASELINE_SEED", erows)
    assert R.main(["select", "--root", str(root), "--stage", "BASELINE_SEED"]) == 0
    sels = json.loads((root / "stages/BASELINE_SEED/SELECTION.json").read_text())
    assert sels["outcome"] == "SELECTED" and all(b["replicate_ids"] == [0, 1, 2, 3, 4] for b in sels["best_config_by_family"].values())
