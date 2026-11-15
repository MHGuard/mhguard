"""P8J1 operations layer: seeds, schedule/OOF map, sampler/monitor, driver (bounded), selector, package, lock, feature cache, scorers, OOF."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.p8j1 import cells as CE  # noqa: E402
from mhguard.p8j1 import driver as DR  # noqa: E402
from mhguard.p8j1 import feature_cache as FC  # noqa: E402
from mhguard.p8j1 import lock as LK  # noqa: E402
from mhguard.p8j1 import oof as OO  # noqa: E402
from mhguard.p8j1 import package as PK  # noqa: E402
from mhguard.p8j1 import sampler as SA  # noqa: E402
from mhguard.p8j1 import schedule as SC  # noqa: E402
from mhguard.p8j1 import scorers as SR  # noqa: E402
from mhguard.p8j1 import seeds as SD  # noqa: E402
from mhguard.p8j1 import selector as SL  # noqa: E402

from .fixtures import DEFAULT_SCRIPT, RICH_SCRIPT, SWAP_SCRIPT  # noqa: E402
from .test_p8j1_model import PAIR_SCRIPT  # noqa: E402
from .test_view_v2 import build_views  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
NUM = DR.NumericConfig(lr=1e-2, weight_decay=1e-4, batch=2, tau=0.1, alpha=0.3, patience=2, epochs_max=6, updates_per_epoch=2, eval_every=2, h=16, z=8, rank=8)


def test_seed_rule_is_deterministic_and_63_bit():
    s1 = SD.derive_seed(SD.MASTER_SEED, "MH", "P8_1_CORE", "P8J1_R1_SET_MIX_L2_GATE", 0, None, "model_initialization")
    s2 = SD.derive_seed(SD.MASTER_SEED, "MH", "P8_1_CORE", "P8J1_R1_SET_MIX_L2_GATE", 0, None, "model_initialization")
    s3 = SD.derive_seed(SD.MASTER_SEED, "MH", "P8_1_CORE", "P8J1_R1_SET_MIX_L2_GATE", 1, None, "model_initialization")
    assert s1 == s2 != s3 and 0 <= s1 < 2 ** 63
    with pytest.raises(ValueError):
        SD.derive_seed(SD.MASTER_SEED, "MH", "P8_1_CORE", "x", 0, None, "not_a_role")
    b = SD.seed_bundle("MH", "P8_1_CORE", "x", 0)
    assert set(b) == {"model_initialization", "synthetic_corruption", "batching", "monitor_set"} and len(set(b.values())) == 4


def test_schedule_and_fold_map(tmp_path):
    f = tmp_path / "m.py"; f.write_text("m")
    reg = CE.build_registry([f], [f])
    sched = SC.core_schedule(reg)
    assert sched["n_fits"] == 192 and sched["fits"][0]["candidate_id"] == CE.ANCHORS[0] and sched["fits"][0]["anchor"]
    assert len({r["fit_id"] for r in sched["fits"]}) == 192 and all(r["numeric_portfolio_id"] == SC.NUMERIC_PLACEHOLDER for r in sched["fits"])
    assert SC.budget_arithmetic_ok()
    split = json.loads((REPO / "configs/phase2/task_split_successor_v4.json").read_text())
    fm = SC.oof_fold_map(split["partition"]["D_dev"])
    assert sorted(int(t) for t in fm["task_to_fold"]) == sorted(split["partition"]["D_dev"]) and all(len(v) == 3 for v in fm["fold_to_tasks"].values())
    assert fm == SC.oof_fold_map(split["partition"]["D_dev"])          # deterministic


def _data(tmp_path):
    units = {}
    task_of = {}
    for name, script, task in (("U1", RICH_SCRIPT, 1), ("U2", PAIR_SCRIPT, 2), ("U3", SWAP_SCRIPT, 3), ("U4", RICH_SCRIPT, 18)):
        _, views, _ = build_views(tmp_path, script, name=name)
        units[name] = views
        task_of[name] = task
    return DR.FitData(units, task_of)


def test_sampler_excludes_monitor_tasks_and_monitor_set_is_fixed(tmp_path):
    data = _data(tmp_path)
    s = SA.TaskBalancedSampler(data.views_by_unit, data.task_of_unit, fit_tasks=[1, 2, 3, 18], monitor_tasks=[18], seed=1)
    draws = s.draw(50)
    assert all(data.task_of_unit[u] != 18 for u, _ in draws) and {data.task_of_unit[u] for u, _ in draws} == {1, 2, 3}
    cfg = CE.CellConfig("R1", "SET", "MIX", "L2", "GATE", h=16, z=8)
    m1 = SA.MonitorSet.build(cfg, data.views_by_unit, data.task_of_unit, [18], seed=5, alpha=0.3)
    m2 = SA.MonitorSet.build(cfg, data.views_by_unit, data.task_of_unit, [18], seed=5, alpha=0.3)
    assert len(m1.items) == 1 and torch.equal(m1.items[0][1].source_embedding_unit, m2.items[0][1].source_embedding_unit)


def test_driver_bounded_fit_record_resume_and_cap(tmp_path):
    data = _data(tmp_path)
    job = DR.FitJob("t|P8_1_CORE|r0", "P8J1_R1_SET_MIX_L2_GATE", "P8_1_CORE", 0, NUM, SD.seed_bundle("MH", "P8_1_CORE", "P8J1_R1_SET_MIX_L2_GATE", 0),
                    fit_tasks=[1, 2, 3, 18], monitor_tasks=[18], max_updates=5)
    out = tmp_path / "fit"
    rec = DR.fit_candidate(job, data, out)
    assert rec["status_and_attempts"]["status"] == "COMPLETED" and rec["fit_summary"]["updates"] == 5
    assert rec["fit_summary"]["counts_toward_p8_quota"] is False and (out / "best.pt").is_file() and (out / "semantic_reference.npz").is_file()
    assert rec["selected_checkpoint_and_model_artifact_uri"]["reference"]["rows"] > 0
    assert rec["derived_seed"] == job.seeds and rec["realized_config"]["cell"]["candidate_id"] if "candidate_id" in rec["realized_config"]["cell"] else True
    # a completed record is immutable: re-running returns it unchanged
    assert DR.fit_candidate(job, data, out) == rec
    # an update cap that falls exactly on an epoch boundary leaves no empty epoch record (measurement runner reads the last epoch)
    jc = DR.FitJob("tc", "P8J1_R1_SET_MIX_L2_GATE", "P8_1_CORE", 0, DR.NumericConfig(**{**NUM.__dict__, "epochs_max": 6, "updates_per_epoch": 2}),
                   SD.seed_bundle("MH", "P8_1_CORE", "P8J1_R1_SET_MIX_L2_GATE", 0), fit_tasks=[1, 2, 3, 18], monitor_tasks=[18], max_updates=4, family_params={"measure_module_grads": True})
    rc = DR.fit_candidate(jc, data, tmp_path / "fitc")
    hc = rc["fit_summary"]["history"]
    assert sum(h["successful_this_epoch"] for h in hc) == 4 and all(0 < h["successful_this_epoch"] <= 2 for h in hc) and rc["fit_summary"]["stop_reason"] == "ENGINEERING_UPDATE_CAP"
    assert rc["realized_config"]["epoch_definition"] == DR.EPOCH_RULE and rc["realized_config"]["updates_per_epoch_realized"] == 2 and rc["realized_config"]["n_optimizer_episodes"] == 3
    assert rc["realized_config"]["optimizer"] == {"optimizer": "Adam", "scheduler": "COSINE_T_MAX_10_ETA_MIN_1E-5", "grad_clip_norm": None} and "lr" in hc[0]
    # scheduler registry: SGDR restarts and warmup produce the expected per-epoch lr shapes
    import torch.nn as _nn
    for key, warm, expect in (("SGDR_T0_10_TMULT_1_ETA_MIN_1E-5", 0, lambda lrs: lrs[10] > lrs[9] and abs(lrs[0] - lrs[10]) < 1e-9),
                              ("SGDR_T0_10_TMULT_2_ETA_MIN_1E-5", 0, lambda lrs: lrs[10] > lrs[9] and lrs[30] > lrs[29] and lrs[20] < lrs[10]),
                              ("COSINE_T_MAX_EPOCHS_MAX_ETA_MIN_1E-5", 0, lambda lrs: all(a >= b for a, b in zip(lrs, lrs[1:]))),
                              ("COSINE_T_MAX_10_ETA_MIN_1E-5", 3, lambda lrs: lrs[0] < lrs[1] < lrs[2] and lrs[2] <= 1e-2 * 1.0001)):
        m = _nn.Linear(2, 2)
        opt, sched = DR.make_optimizer(m, DR.NumericConfig(**{**NUM.__dict__, "epochs_max": 40, "scheduler": key, "warmup_epochs": warm}))
        lrs = []
        for _ in range(40):
            lrs.append(opt.param_groups[0]["lr"]); opt.step(); sched.step()
        assert expect(lrs), (key, [round(x, 6) for x in lrs[:32]])
    with pytest.raises(ValueError, match="unregistered scheduler"):
        DR.make_optimizer(_nn.Linear(2, 2), DR.NumericConfig(**{**NUM.__dict__, "scheduler": "LINEAR"}))
    assert hc[-1]["grad_norm_by_module"] and "film" in hc[-1]["grad_norm_by_module"] and hc[-1]["effective_change"]
    # kill/resume parity: the same job is interrupted at an epoch boundary and resumed; history, best epoch, weights and
    # reference bank must equal the uninterrupted run (review A6 acceptance test)
    job3 = DR.FitJob("t3", "P8J1_R0_MEAN_GAUSS_L0_CONCAT", "P8_1_CORE", 0, DR.NumericConfig(**{**NUM.__dict__, "epochs_max": 4}),
                     SD.seed_bundle("MH", "P8_1_CORE", "P8J1_R0_MEAN_GAUSS_L0_CONCAT", 0), fit_tasks=[1, 2, 3, 18], monitor_tasks=[18], max_updates=100)
    out2, out3 = tmp_path / "fit2", tmp_path / "fit3"
    full = DR.fit_candidate(job3, data, out3)
    with pytest.raises(DR.WorkerPreempted):
        DR.fit_candidate(job3, data, out2, _interrupt_after_epoch=1)
    assert (out2 / "state.pt").is_file() and json.loads((out2 / "RUN_RECORD.json").read_text())["status_and_attempts"]["status"] == "RUNNING"
    resumed = DR.fit_candidate(job3, data, out2)
    assert [h["mean_loss"] for h in resumed["fit_summary"]["history"]] == [h["mean_loss"] for h in full["fit_summary"]["history"]]
    assert any(a["kind"] == "RESUME_FROM_STATE" for a in resumed["status_and_attempts"]["attempts"])
    assert resumed["selected_checkpoint_and_model_artifact_uri"]["best_epoch"] == full["selected_checkpoint_and_model_artifact_uri"]["best_epoch"]
    w2 = torch.load(out2 / "best.pt", map_location="cpu", weights_only=True)["model"]; w3 = torch.load(out3 / "best.pt", map_location="cpu", weights_only=True)["model"]
    assert all(torch.equal(w2[k], w3[k]) for k in w3)
    assert np.array_equal(np.load(out2 / "semantic_reference.npz")["z"], np.load(out3 / "semantic_reference.npz")["z"])
    # a different training identity may never reuse or overwrite the directory
    job4 = DR.FitJob("t4", "P8J1_R0_MEAN_GAUSS_L0_CONCAT", "P8_1_CORE", 0, DR.NumericConfig(**{**NUM.__dict__, "epochs_max": 5}), job3.seeds,
                     fit_tasks=[1, 2, 3, 18], monitor_tasks=[18], max_updates=100)
    with pytest.raises(DR.JobIdentityMismatch):
        DR.fit_candidate(job4, data, out2)
    assert (out2 / "REFUSAL.json").is_file()
    # completed reuse is verified against the artifacts: a tampered best.pt is refused
    (out3 / "best.pt").write_bytes(b"tampered")
    with pytest.raises(DR.CompletedArtifactMismatch):
        DR.fit_candidate(job3, data, out3)
    # production admission: an unbound job outside engineering is refused before any training
    prod = DR.FitJob("t5", "P8J1_R0_MEAN_GAUSS_L0_CONCAT", "P8_1_CORE", 0, NUM, job3.seeds, fit_tasks=[1, 2, 3, 18], monitor_tasks=[18], budget_line="MH_SEARCH", purpose="INTERIM_DFIT_CLEAN")
    with pytest.raises(DR.FitAdmissionError, match="production fit refused"):
        DR.fit_candidate(prod, data, tmp_path / "fit5")
    # data admission: a unit outside the explicit allowlists is refused
    with pytest.raises(DR.FitAdmissionError, match="allowlists"):
        DR.FitData(data.views_by_unit, data.task_of_unit, optimizer_units=list(data.views_by_unit)[:1], monitor_units=[])


def test_selector_rules():
    def row(cid, tpr, fpr=0.03, cov=0.99, ap=0.5, disp=0.0, lat=1.0, arch=None, port="p0"):
        return {"candidate_id": cid, "architecture_id": arch or cid, "numeric_portfolio_id": port, "scorer_id": "KNN10", "scoring_mode": "SEM",
                "tpr": dict(zip(SL.FAMILIES, tpr)), "clean_role_macro_fpr": fpr, "per_role_fpr": {"INSERT": (0.05, True)},
                "coverage_overall": cov, "coverage_per_family": {f: cov for f in SL.FAMILIES}, "macro_ap": ap, "seed_dispersion": disp, "latency": lat,
                "replicate_ids": [0, 1, 2, 3, 4], "replicates_complete": True}
    assert abs(SL.J({f: t for f, t in zip(SL.FAMILIES, [0.8, 0.6, 0.4, 0.2])}) - (0.75 * 0.5 + 0.25 * 0.2)) < 1e-12
    rows = [row("A", [0.9, 0.9, 0.9, 0.9]), row("B", [0.9, 0.9, 0.9, 0.89], ap=0.9), row("C", [0.5, 0.5, 0.5, 0.5]),
            row("D", [0.95, 0.95, 0.95, 0.95], fpr=0.2), row("E", [0.6, 0.6, 0.6, 0.6], cov=0.5)]
    ranked = SL.rank(rows)
    assert [r["candidate_id"] for r in ranked[:2]] == ["B", "A"]          # within the 0.01 band the higher macro AP wins
    assert not [r for r in ranked if r["candidate_id"] == "D"][0]["eligible"] and "COVERAGE_OVERALL_BELOW_0.95" in [r for r in ranked if r["candidate_id"] == "E"][0]["ineligibility"]
    assert SL.retain_eight(rows)["retained"][:3] == ["B", "A", "C"]
    niche = [row(f"N{i}", [0.3, 0.3, 0.3, 0.3]) for i in range(6)] + [row("Z", [0.1, 0.1, 0.1, 0.95])]
    kept = SL.retain_eight(niche)["retained"]
    assert "Z" in kept and len(kept) == 7
    assert SL.six_finalists(rows)["outcome"] == "SELECTED" and SL.terminal([row("X", [0.1] * 4, fpr=0.5)])["scientific_outcome"] == "NO_ELIGIBLE_CONFIG"
    t = SL.terminal(rows)
    assert t["selected_variant"] == "P8J1_WINNER" and t["selected_configuration"]["deployment_replicate"] == 0
    # review B1: six finalists are six DIFFERENT training configurations even when one configuration tops every scorer/mode
    multi = [dict(row("A", [0.9, 0.9, 0.9, 0.9], ap=0.9 - 0.01 * k), scorer_id=f"KNN{k}", scoring_mode="SEM") for k in (5, 10, 20)] + \
            [dict(row("A", [0.9, 0.9, 0.9, 0.9], ap=0.8), scoring_mode="DUAL")] + [row("B", [0.8] * 4), row("C", [0.7] * 4), row("A", [0.6] * 4, port="p1")]
    f6 = SL.six_finalists(multi)
    assert f6["unique_training_configurations"] == len(f6["finalists"]) == 4 and f6["finalists"][0] == "A|p0" and "A|p1" in f6["finalists"]
    # review B2: incomplete replicate sets are PENDING, not eligible and not NO_ELIGIBLE_CONFIG
    part = [dict(row("A", [0.9] * 4), replicate_ids=[0], replicates_complete=False, pending_reason="have [0], need [0, 1]")]
    assert SL.retain_eight(part)["outcome"] == "PENDING" and SL.six_finalists(part)["outcome"] == "PENDING" and SL.terminal(part)["scientific_outcome"] == "PENDING"
    assert not SL.rank(part)[0]["eligible"] and SL.rank(part)[0]["ineligibility"][0].startswith("REPLICATES_INCOMPLETE")
    # review B3: None/NaN metrics never become 0/1; the row is typed ineligible
    nan_row = row("Q", [0.9, None, 0.9, 0.9]); nan_row["macro_ap"] = float("nan")
    e = SL.eligible(nan_row)
    assert not e["eligible"] and any(x.startswith("TPR_UNDEFINED") for x in e["reasons"]) and "MACRO_AP_UNDEFINED" in e["reasons"]


def test_package_write_verify_and_lock_draft(tmp_path):
    w = {k: {"a": torch.zeros(2)} for k in range(5)}
    d = PK.write_package(tmp_path / "pkg", model_config={"candidate_id": "x"}, weights_by_replicate=w, encoder_spec={"m": 1}, projection_contract={"unit": True},
                         p5_role_vocabulary=["INSERT", "FETCH", "LOCK", "REDUNDANT_INDEX", "VACUUM"],
                         semantic_reference_by_replicate={k: {"z": np.zeros((3, 2)), "rows": [{"role": "INSERT"}] * 3} for k in range(5)},
                         flow_reference=None, calibration_by_replicate={k: {"arrays": {"raw_sem": np.zeros(3), "role_index": np.array([0, 1, 2])}, "manifest": {"rung": "global"}} for k in range(5)},
                         scorer_by_replicate={k: SR.NormalScorer("KNN5").fit(np.random.default_rng(k).normal(size=(30, 2)), ["INSERT"] * 30) for k in range(5)},
                         scoring_policy={"mode": "SEM", "scorer_id": "KNN5"}, lock_text="status: DRAFT\n", fit_provenance={}, metrics_dev={})
    assert set(d) == set(PK.REQUIRED_FILES)
    v = PK.verify_package(tmp_path / "pkg")
    assert v["ok"], v
    with pytest.raises(ValueError):
        PK.write_package(tmp_path / "pkg2", model_config={}, weights_by_replicate={0: {"a": torch.zeros(1)}}, encoder_spec={}, projection_contract={},
                         p5_role_vocabulary=["INSERT"], semantic_reference_by_replicate={}, flow_reference=None, calibration_by_replicate={}, scorer_by_replicate={},
                         scoring_policy={}, lock_text="", fit_provenance={}, metrics_dev={})
    f = tmp_path / "m.py"; f.write_text("m")
    reg = CE.build_registry([f], [f])
    sched = SC.core_schedule(reg)
    split = REPO / "configs/phase2/task_split_successor_v4.json"
    fm = SC.oof_fold_map(json.loads(split.read_text())["partition"]["D_dev"])
    lock = LK.build_lock(registry=reg, schedule=sched, fold_map=fm, split_path=split, encoder_spec={"model": "x"}, encoder_spec_hash="h",
                         role_vocabulary=list(PK.ROLE_INDEX_ORDER), numeric_portfolios=None, comparator_bindings=None,
                         dataset_ids={"canonical_trace_dataset_id": "LATE_BIND_VALIDATED_P4"}, monitor_tasks=[18, 30, 32, 50, 57],
                         fit_tasks=[t for t in range(1, 61) if t not in (18, 30, 32, 50, 57)], calibration_policy={"alpha": 0.05})
    assert lock["status"] == "DRAFT_UNRATIFIED" and any("UNRATIFIED" in u for u in lock["unresolved"]) and len(lock["fit_partition"]["candidate_fit_tasks"]) == 55
    assert "status" in LK.dump_yaml(lock)


def test_feature_cache_round_trip(tmp_path):
    _, views, _ = build_views(tmp_path, RICH_SCRIPT)
    p = tmp_path / "fc" / "U.pt"
    FC.save_unit_views(views, p)
    back = FC.load_unit_views(p)
    assert len(back) == len(views) and torch.equal(back[1].source_embedding_unit, views[1].source_embedding_unit)
    assert back[1].arc_history_source_indices.bags() == views[1].arc_history_source_indices.bags() and back[1].view_id == views[1].view_id


def test_nine_scorers_fit_and_score_with_support():
    rng = np.random.default_rng(0)
    roles = ["INSERT"] * 40 + ["LOCK"] * 25 + ["VACUUM"] * 5
    z = rng.normal(size=(70, 6))
    for sid in SR.SCORER_IDS:
        s = SR.NormalScorer(sid).fit(z, roles, seed=1)
        v, why = s.score(rng.normal(size=6), "INSERT")
        assert v is not None and np.isfinite(v) and why is None, sid
        v2, why2 = s.score(rng.normal(size=6), "VACUUM")
        assert v2 is None and why2 == "SEMANTIC_ROLE_SUPPORT_MISSING"
        if sid.startswith("SPHERICAL"):
            assert s.state["INSERT"]["prototypes"].shape[0] == int(sid[-1])
    sc = SR.NormalScorer("CENTROID_UNIT_MEAN").fit(z, roles)
    mu = SR._unit(z[:40]).mean(axis=0)
    assert sc.score(mu, "INSERT")[0] < 1e-9                              # the unit-row mean itself is at distance 0


def _oof_rows(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    tasks = json.loads((REPO / "configs/phase2/task_split_successor_v4.json").read_text())["partition"]["D_dev"]
    for t in tasks:
        for cond in [OO.CLEAN] + list(OO.FAMILIES):
            for b in range(2):
                for a in range(4):
                    role = ["INSERT", "LOCK", "FETCH", "VACUUM"][a]
                    lab = (cond != OO.CLEAN) and a < 2
                    raw = rng.normal(loc=(1.0 if lab else 0.0), scale=0.5)
                    rows.append({"candidate_id": "c", "architecture_id": "c", "scorer_id": "KNN10", "replicate_id": 0, "unit_id": f"u{t}{cond}{b}",
                                 "task_id": t, "block_id": f"b{t}{b}", "condition": cond, "actor_id": f"a{a}", "checkpoint": 1, "role": role,
                                 "raw_sem": raw, "flow": None, "label": lab})
    return rows


def test_oof_evaluator_sem_and_typed_undefined():
    split = json.loads((REPO / "configs/phase2/task_split_successor_v4.json").read_text())
    fm = SC.oof_fold_map(split["partition"]["D_dev"])
    rows = _oof_rows()
    m = OO.oof_evaluate(rows, fm, "SEM")
    assert m["n_rows"] == len(rows) and m["coverage_overall"] > 0.9 and all(m["tpr"][f] is not None for f in OO.FAMILIES)
    assert 0.0 <= m["clean_role_macro_fpr"] <= 1.0 and m["macro_ap"] is not None and m["K_distribution"].get(1, 0) > 0
    assert m["selector_row"]["tpr_defined"][OO.FAMILIES[0]] is True
    # DUAL with no flow rows: every row K=1 (flow typed absent) and metrics still defined
    d = OO.oof_evaluate(rows, fm, "DUAL")
    assert d["K_distribution"].get(2, 0) == 0 and d["coverage_overall"] == m["coverage_overall"]
    # clean-only rows: TPR/AP undefined, FPR defined
    clean = [r for r in rows if r["condition"] == OO.CLEAN]
    c = OO.oof_evaluate(clean, fm, "SEM")
    assert all(c["tpr"][f] is None for f in OO.FAMILIES) and c["macro_ap"] is None and c["clean_role_macro_fpr"] is not None
    with pytest.raises(ValueError):
        OO.oof_evaluate([dict(rows[0], task_id=1)], fm, "SEM")            # a non-D_dev task is a split violation
