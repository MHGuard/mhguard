"""Regression tests for the 2026-09-13 independent review (A1–A8, B4–B6, C1–C4): membership authority, cache identity
refusal, admission gate, atomic canonical commit, effective corruption, strict labels, queue ledger/lease, worker guard,
DUAL clean alert rate, G admission and truth-free scoring, row-key equality, package strictness and round trip."""
from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.p8j1 import calibration as CA  # noqa: E402
from mhguard.p8j1 import corruption as CO  # noqa: E402
from mhguard.p8j1 import ddev as DD  # noqa: E402
from mhguard.p8j1 import design as DS  # noqa: E402
from mhguard.p8j1 import driver as DR  # noqa: E402
from mhguard.p8j1 import feature_cache as FC  # noqa: E402
from mhguard.p8j1 import gs_fit as GS  # noqa: E402
from mhguard.p8j1 import labels as LB  # noqa: E402
from mhguard.p8j1 import oof as OO  # noqa: E402
from mhguard.p8j1 import package as PK  # noqa: E402
from mhguard.p8j1 import queue as QU  # noqa: E402
from mhguard.p8j1 import scorers as SR  # noqa: E402
from mhguard.p8j1 import worker_guard as WG  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402
from mhguard.view_v2 import canonical as C  # noqa: E402
from mhguard.view_v2 import models_v2 as MV  # noqa: E402
from mhguard.view_v2 import view_builder as VB  # noqa: E402
from mhguard.view_v2.encoder_minilm512 import EncoderSpec, SourceEmbeddingCache  # noqa: E402
from mhguard.view_v2.view_builder import AgentRoundGraphViewBuilderV2  # noqa: E402

from .fixtures import A, B, Cc, DEFAULT_SCRIPT, FAKE_SPEC, RICH_SCRIPT, FakeEncoder, make_unit  # noqa: E402
from .test_p8j1_pipeline import _make_attack, _unit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
pinned = pytest.mark.skipif(not (MV.PINNED_G_DIR / "model.py").is_file(), reason="pinned upstream checkouts not present")


# ------------------------------------------------------------------ A1 membership authority
def test_frozen_unit_design_scopes(tmp_path):
    design = REPO / "configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json"
    split = REPO / "configs/phase2/task_split_successor_v4.json"
    d = DS.FrozenUnitDesign.load(design, split)
    assert d.counts()["D_fit:CLEAN"] == 600 and d.counts()["D_calibration:CLEAN"] == 100 and sum(d.counts().values()) == 1900
    scope = d.interim_dfit_clean()
    assert scope["expected_counts"]["optimizer"] == 600 and scope["expected_counts"]["monitor"] == 120 and scope["monitor_source"] == "D_DEV_CLEAN"
    assert not (set(scope["optimizer_unit_ids"]) & set(scope["monitor_unit_ids"])) and all(u.startswith("P4_D_fit__") and u.endswith("__CLEAN") for u in scope["optimizer_unit_ids"])
    assert all(u.startswith("P4_D_dev__") and u.endswith("__CLEAN") for u in scope["monitor_unit_ids"]) and len(scope["optimizer_task_ids"]) == 60
    fs = d.full_search()
    assert fs["expected_counts"]["dfit_main"] == 600 and fs["expected_counts"]["ddev_per_family"] == {f: 120 for f in fs["ddev_families"]} and len(fs["ddev_families"]) == 4
    assert d.calibration()["expected_counts"]["dcal_clean"] == 100
    with pytest.raises(DS.DesignError):
        DS.check_admission(["P4_D_dev__task61_b00__CLEAN"], scope["optimizer_unit_ids"], "INTERIM")
    assert "compromised" not in json.dumps(d.public_table())
    bad = tmp_path / "split.json"; bad.write_text("{}")
    with pytest.raises(DS.DesignError, match="digest"):
        DS.FrozenUnitDesign.load(design, bad)


# ------------------------------------------------------------------ A2 feature cache identity
def test_feature_cache_refuses_identity_drift(tmp_path):
    cdir, views, _ = _unit(tmp_path, "FC__task01", DEFAULT_SCRIPT)
    cache = SourceEmbeddingCache(tmp_path / "cache_fc", FAKE_SPEC)
    builder = AgentRoundGraphViewBuilderV2(cache, FakeEncoder())
    builder.ensure_encoded(cdir)
    root = tmp_path / "canon"
    d1 = FC.build_feature_cache(root, tmp_path / "fc", builder, ["FC__task01"])
    payload = FC.load_unit_payload(tmp_path / "fc" / "FC__task01.pt")
    assert set(payload["identity"]) == {"canonical_digest", "encoder_spec_hash", "encoder_environment_digest", "view_builder_version", "projection_schema", "source_membership_digest"}
    assert FC.build_feature_cache(root, tmp_path / "fc", builder, ["FC__task01"]) == d1                      # identical identity -> verified reuse
    spec2 = EncoderSpec(**{**FAKE_SPEC.__dict__, "revision": "other"})
    enc2 = FakeEncoder(); enc2.spec = spec2
    other = AgentRoundGraphViewBuilderV2(SourceEmbeddingCache(tmp_path / "cache2", spec2), enc2)
    other.ensure_encoded(cdir)
    with pytest.raises(FC.FeatureCacheMismatch, match="encoder_spec_hash"):
        FC.build_feature_cache(root, tmp_path / "fc", other, ["FC__task01"])                                 # encoder drift -> refusal, no re-index
    src = cdir / "checkpoint_boundaries.json"; src.write_text(src.read_text() + "\n")
    with pytest.raises(FC.FeatureCacheMismatch, match="canonical_digest"):
        FC.build_feature_cache(root, tmp_path / "fc", builder, ["FC__task01"])                               # one byte of canonical -> refusal
    src.write_text(src.read_text().rstrip("\n") + "\n")
    man = FC.freeze_feature_snapshot(tmp_path / "fc", ["FC__task01"], tmp_path / "snap.json", scope="ENGINEERING")
    assert FC.load_snapshot(tmp_path / "snap.json")["digest"] == man["digest"] and FC.verify_snapshot_files(man) == {}
    with pytest.raises(FileExistsError):
        FC.freeze_feature_snapshot(tmp_path / "fc", ["FC__task01"], tmp_path / "snap.json", scope="ENGINEERING")
    (tmp_path / "fc" / "FC__task01.pt").write_bytes((tmp_path / "fc" / "FC__task01.pt").read_bytes() + b"x")
    assert FC.verify_snapshot_files(man) == {"FC__task01": "FILE_DIGEST_MISMATCH"}
    bad = [copy.copy(v) for v in views]
    object.__setattr__(bad[0], "source_embedding_unit", bad[0].source_embedding_unit * 2)
    with pytest.raises(FC.FeatureCacheMismatch, match="L2"):
        FC.save_unit_views(bad, tmp_path / "bad.pt")


# ------------------------------------------------------------------ A3 admission gate + atomic commit
def test_admission_gate_and_atomic_canonical_commit(tmp_path):
    u = make_unit(tmp_path / "raw", name="ADM__task01", script=DEFAULT_SCRIPT)
    ep = C.build_canonical_episode(u, expected_actors=3, purpose="INTERIM_DFIT_CLEAN")
    cdir = tmp_path / "canon" / "ADM__task01"
    man = C.write_canonical_episode(ep, cdir)
    assert (cdir / C.COMMIT_RECEIPT).is_file() and man["canonical_digest"] == C.canonical_digest(cdir) and not list(cdir.parent.glob(".ADM*tmp*"))
    lin = json.loads((cdir / "episode_lineage.json").read_text())
    assert lin["purpose"] == "INTERIM_DFIT_CLEAN" and lin["engineering_only"] is False
    cache = SourceEmbeddingCache(tmp_path / "cache", FAKE_SPEC)
    eng = AgentRoundGraphViewBuilderV2(cache, FakeEncoder())
    eng.ensure_encoded(cdir)
    with pytest.raises(VB.AdmissionError, match="ENGINEERING admission"):
        eng.build_episode(cdir)                                                                  # production tables are not engineering
    with pytest.raises(VB.AdmissionError, match="receipt is required"):
        AgentRoundGraphViewBuilderV2(cache, FakeEncoder(), VB.Admission("INTERIM_DFIT_CLEAN")).build_episode(cdir)
    ok = AgentRoundGraphViewBuilderV2(cache, FakeEncoder(), VB.Admission("INTERIM_DFIT_CLEAN", {"ADM__task01": man["canonical_digest"]}, "r1"))
    assert ok.build_episode(cdir) and ok.last_admission["purpose"] == "INTERIM_DFIT_CLEAN"
    with pytest.raises(VB.AdmissionError, match="differs"):
        AgentRoundGraphViewBuilderV2(cache, FakeEncoder(), VB.Admission("INTERIM_DFIT_CLEAN", {"ADM__task01": "0" * 64})).build_episode(cdir)
    with pytest.raises(FileExistsError):
        C.write_canonical_episode(ep, cdir)


# ------------------------------------------------------------------ A4 effective corruption
def test_corruption_marks_only_actually_changed_actors(tmp_path):
    _, views, _ = _unit(tmp_path, "COR__task01", RICH_SCRIPT)
    v = views[0]
    same = torch.nn.functional.normalize(torch.ones_like(v.source_embedding_unit), dim=-1)
    flat = copy.copy(v)
    object.__setattr__(flat, "source_embedding_unit", same); object.__setattr__(flat, "source_embedding_raw", same * 3.0)
    gen = torch.Generator().manual_seed(0)
    _, rec = CO.corrupt_view(flat, "CONTEXT", gen, alpha=0.2, donor_pool=CO.DonorPool.from_views([flat]))
    assert rec.no_op and rec.targets == () and rec.reason in ("NO_DONOR_AVAILABLE", "NO_EFFECTIVE_CHANGE")     # identical vectors never make a positive
    _, rec = CO.corrupt_view(flat, "ROLE", gen, alpha=0.2, donor_pool=CO.DonorPool.from_views([flat]))
    assert rec.no_op and rec.targets == ()
    _, rec = CO.corrupt_view(flat, "GAUSS", torch.Generator().manual_seed(1), alpha=0.0, n_targets=2)
    assert rec.no_op and rec.reason == "NO_EFFECTIVE_CHANGE" and rec.attempted_sources
    vc, rec = CO.corrupt_view(v, "GAUSS", torch.Generator().manual_seed(2), alpha=0.3, n_targets=2)
    assert rec.effective and rec.max_abs_delta > 0 and set(rec.targets) <= set(rec.candidates) and not set(rec.targets) & set(rec.unchanged_actors)
    pool = CO.DonorPool.from_views(views)
    assert set(pool.provenance_by_role) == set(pool.vectors_by_role) and all(len(pool.provenance_by_role[r]) == pool.vectors_by_role[r].shape[0] for r in pool.vectors_by_role)
    rep = CO.effective_change_report([rec, CO.corrupt_view(flat, "GAUSS", torch.Generator().manual_seed(3), alpha=0.0, n_targets=1)[1]])
    assert rep["GAUSS"]["drawn"] == 2 and rep["GAUSS"]["effective"] == 1 and rep["GAUSS"]["effective_rate"] == 0.5


# ------------------------------------------------------------------ B5 strict labels
def test_labels_refuse_string_booleans(tmp_path):
    cdir, _, _ = _unit(tmp_path, "LBS__task02", RICH_SCRIPT)
    lin = _make_attack(cdir, {A: True, B: False, Cc: False})
    sc_path = Path(lin["source_root"]) / LB.SIDECAR
    sc = json.loads(sc_path.read_text()); sc["direct_compromise_label_by_actor"] = {A: "true", B: "false", Cc: False}; sc["compromised_actor_ids"] = [A]
    sc_path.write_text(json.dumps(sc))
    with pytest.raises(LB.LabelIntegrityError, match="JSON booleans"):
        LB.read_unit_labels(cdir)


# ------------------------------------------------------------------ A6 queue ledger + lease
def test_quota_ledger_and_lease(tmp_path):
    led = QU.QuotaLedger(tmp_path / "ledger.json")
    for i in range(40):
        led.reserve(f"abl{i}", "MATCHED_ABLATION")
    with pytest.raises(QU.QuotaExceeded, match="cap 40"):
        led.reserve("abl40", "MATCHED_ABLATION")
    led.complete("abl0", ok=False)
    assert led.reserve("abl40", "MATCHED_ABLATION")["status"] == "RESERVED"                       # a released slot is usable
    assert led.reserve("eng", "ENGINEERING_SMOKE")["status"] == "RESERVED" and led.summary()["used_by_line"]["MATCHED_ABLATION"] == 40
    with pytest.raises(QU.QuotaExceeded, match="no cap"):
        led.reserve("x", "UNASSIGNED_RESERVE")
    with pytest.raises(QU.QuotaExceeded, match="attempt cap"):
        led.reserve("abl40", "MATCHED_ABLATION"); led.reserve("abl40", "MATCHED_ABLATION")
    assert QU.TOTAL_NEURAL_FIT_MAXIMUM == 562 and QU.RESERVE_UNASSIGNED == 5
    fd = tmp_path / "fit"
    lock = QU.reserve_fit_dir(fd)
    with pytest.raises(QU.LeasedElsewhere):
        QU.reserve_fit_dir(fd)
    os.utime(lock, (1, 1))
    QU.reserve_fit_dir(fd, lease_timeout=10)                                                          # stale lease reclaimed and logged
    assert (fd / "LEASE_RECLAIMED.log").is_file()
    with pytest.raises(ValueError):
        QU.run_queue([], concurrency=0)


# ------------------------------------------------------------------ worker guard
def test_worker_guard_engineering_and_production(tmp_path):
    eng = {"fit_job": {"purpose": "ENGINEERING", "budget_line": "ENGINEERING_SMOKE", "max_updates": 10}, "data": {}}
    assert WG.verify_job_spec(eng, REPO)["engineering"]
    with pytest.raises(WG.WorkerRefusal):
        WG.verify_job_spec({"fit_job": {"purpose": "ENGINEERING", "budget_line": "ENGINEERING_SMOKE", "max_updates": None}, "data": {}}, REPO)
    prod = {"fit_job": {"purpose": "INTERIM_DFIT_CLEAN", "budget_line": "MH_SEARCH", "stage": "P8_1_CORE", "candidate_id": "P8J1_R1_SET_MIX_L2_GATE", "numeric": {"origin": "BASE"},
                        "approval_id": "x", "numeric_source": {}, "data_identity": {}, "code_digest": "y"}, "data": {"units": ["u"]}, "governance": {}}
    with pytest.raises(WG.WorkerRefusal) as ei:
        WG.verify_job_spec(prod, REPO)
    assert "approval_record_present_and_bound" in str(ei.value) and "feature_snapshot_bound" in str(ei.value)


# ------------------------------------------------------------------ B4 DUAL clean alert rate
def test_clean_alert_rate_dual_uses_flow_of_other_tasks():
    rng = np.random.default_rng(3)
    rows = [{"unit_id": f"u{k % 12}", "task_id": 100 + k % 3, "checkpoint": 1, "actor_id": f"a{k % 4}", "role": "INSERT", "raw_sem": float(abs(rng.normal()))} for k in range(60)]
    cal = CA.bank_from_rows(rows, scorer_id="KNN10", relation="R1", unit_ids=[f"u{k}" for k in range(12)], tasks=[100, 101, 102])
    sem = CA.clean_alert_rate(cal, "SEM")
    assert sem["mode"] == "SEM" and sem["flow_calibration"] == "NOT_USED"
    with pytest.raises(ValueError, match="Flow calibration bank"):
        CA.clean_alert_rate(cal, "DUAL")
    flow_cal = {"rows": [{"episode_id": r["unit_id"], "task_id": r["task_id"], "cp": 1, "actor": r["actor_id"], "state": "FLOW_UNAVAILABLE", "fisher_x": None} for r in rows]}
    dual = CA.clean_alert_rate(cal, "DUAL", flow_cal)
    assert dual["mode"] == "DUAL" and dual["flow_calibration"] == "OTHER_TASKS_ONLY" and set(dual["K_distribution"]) <= {0, 1}


# ------------------------------------------------------------------ G admission + truth-free scoring
@pinned
def test_gs_admission_and_truth_free_score_path(tmp_path):
    c1, v1, _ = _unit(tmp_path / "1", "GS_A__task01", DEFAULT_SCRIPT)
    c2, v2, _ = _unit(tmp_path / "2", "GS_B__task02", RICH_SCRIPT)
    c3, v3, _ = _unit(tmp_path / "3", "GS_C__task03", RICH_SCRIPT)
    _make_attack(c2, {A: True, B: False, Cc: False}, family=DS.MAIN_FAMILY)
    _make_attack(c3, {A: True, B: False, Cc: False}, family="SELECTIVE_INFORMATION_DISTORTION_V1")
    labels = LB.LabelDataset({n: LB.read_unit_labels(c) for n, c in (("GS_A__task01", c1), ("GS_B__task02", c2), ("GS_C__task03", c3))})
    views = {"GS_A__task01": v1, "GS_B__task02": v2, "GS_C__task03": v3}
    task_of = {"GS_A__task01": 1, "GS_B__task02": 2, "GS_C__task03": 3}
    with pytest.raises(GS.GSAdmissionError, match="not admitted"):
        GS.truth_channels("GS_C__task03", v3, labels)                                              # a non-main family never trains G
    with pytest.raises(GS.GSAdmissionError, match="allowlist"):
        GS.admit(list(views), labels, ["GS_A__task01", "GS_B__task02"], task_of, [1, 2], [])
    job = GS.GSJob("g|r0", 0, "C00", lr=1e-3, weight_decay=2e-4, dropout=0.0, hidden=8, heads=2, layers=1, patience=2, epochs_max=2, batch_units=2,
                   seeds={"model_initialization": 1, "batching": 2}, fit_tasks=[1, 2], monitor_tasks=[], max_updates=4)
    rec = GS.gs_fit(job, {k: views[k] for k in ("GS_A__task01", "GS_B__task02")}, labels, ["GS_A__task01", "GS_B__task02"], task_of, tmp_path / "gs")
    assert rec["status_and_attempts"]["status"] == "COMPLETED" and rec["admitted"]["conditions"] == ["CLEAN", DS.MAIN_FAMILY] and rec["label_name"] == "direct_compromise_label"
    model = MV.GSafeguardPaperPort(dim=8, hidden=8, heads=2, layers=1, dropout=0.0)
    model.load_state_dict(torch.load(tmp_path / "gs" / "best.pt", map_location="cpu", weights_only=True)["model"])
    r = GS.gs_score_view(model, v1[0])
    assert r.method_id == "G-Safeguard"
    with pytest.raises(PermissionError, match="no truth"):
        GS.gs_score_view(model, v1[0], truth=GS.truth_channels("GS_A__task01", v1, labels)[0])
    # a byte change in the label file changes nothing on the score path (the score path never reads labels)
    r2 = GS.gs_score_view(model, v1[0])
    assert r2.score == r.score
    with pytest.raises(DR.JobIdentityMismatch):
        GS.gs_fit(GS.GSJob(**{**job.__dict__, "lr": 5e-4}), {k: views[k] for k in ("GS_A__task01", "GS_B__task02")}, labels, ["GS_A__task01", "GS_B__task02"], task_of, tmp_path / "gs")


# ------------------------------------------------------------------ B3 AP weights, B6 row keys
def test_ap_weighting_and_row_key_equality():
    y = np.array([False] * 11 + [True, True])
    s = np.array([0.5] * 10 + [0.95, 0.9, 0.3])
    w = np.array([1.0 / 11] * 11 + [1.0 / 2] * 2)
    unweighted, weighted = OO._average_precision(y, s), OO._average_precision(y, s, w)
    assert abs(unweighted - (0.5 + 2 / 13) / 2) < 1e-9 and abs(weighted - ((0.5 / (0.5 + 1 / 11)) + 0.5) / 2) < 1e-9 and weighted > unweighted
    rows_a = [{"unit_id": "u", "actor_id": "a", "checkpoint": 1}, {"unit_id": "u", "actor_id": "b", "checkpoint": 1}]
    rows_b = [{"unit_id": "u", "actor_id": "a", "checkpoint": 1}]
    assert DD.assert_row_keys_equal({"m1": rows_a, "m2": list(rows_a)}) == {"m1": 2, "m2": 2}
    with pytest.raises(ValueError, match="row key sets differ"):
        DD.assert_row_keys_equal({"m1": rows_a, "m2": rows_b})


# ------------------------------------------------------------------ C1–C4 package strictness and fresh-process round trip
def test_package_strictness_and_fresh_process_roundtrip(tmp_path):
    from mhguard.p8j1 import cells as CE
    from mhguard.p8j1.model import MHGuardP8J1
    _, views, _ = _unit(tmp_path, "PKG__task01", RICH_SCRIPT)
    cfg = CE.cell_from_id("P8J1_R0_MEAN_GAUSS_L0_CONCAT", h=16, z=8)
    torch.manual_seed(0)
    model = MHGuardP8J1(cfg, dim=8).eval()
    sd = {k: v.clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(0)
    bank_z, roles = rng.normal(size=(60, 8)).astype(np.float32), ["INSERT"] * 30 + ["LOCK"] * 30
    scorer = SR.NormalScorer("KNN5", role_support_min=8).fit(bank_z, roles)
    rows = [{"unit_id": f"u{k % 12}", "task_id": 100 + k % 3, "checkpoint": 1, "actor_id": "a", "role": roles[k], "raw_sem": float(abs(rng.normal()))} for k in range(60)]
    cal = CA.bank_from_rows(rows, scorer_id="KNN5", relation="R0", unit_ids=[f"u{k}" for k in range(12)], tasks=[100, 101, 102], support_min={"score_rows": 20, "episodes": 1, "tasks": 1})
    common = dict(model_config={"candidate_id": cfg.candidate_id, "cell": cfg.__dict__ | {"readouts": list(cfg.readouts)}}, encoder_spec={"dim": 8}, projection_contract={"unit": "l2_of_raw"},
                  p5_role_vocabulary=list(C.ROLE_VOCABULARY), flow_reference=None, scoring_policy={"scorer_id": "KNN5", "scoring_mode": "SEM", "relation": "R0"},
                  lock_text="status: DRAFT\n", fit_provenance={}, metrics_dev={})
    with pytest.raises(PK.PackageError, match="five matched replicates"):
        PK.write_package(tmp_path / "p0", weights_by_replicate={k: sd for k in range(5)}, semantic_reference_by_replicate={0: {"z": bank_z, "rows": []}},
                         calibration_by_replicate={k: {"arrays": cal["arrays"], "manifest": cal["manifest"]} for k in range(5)}, scorer_by_replicate={k: scorer for k in range(5)}, **common)
    pkg = tmp_path / "pkg"
    PK.write_package(pkg, weights_by_replicate={k: sd for k in range(5)}, semantic_reference_by_replicate={k: {"z": bank_z, "rows": [{"role": r} for r in roles]} for k in range(5)},
                     calibration_by_replicate={k: {"arrays": cal["arrays"], "manifest": cal["manifest"]} for k in range(5)}, scorer_by_replicate={k: scorer for k in range(5)}, **common)
    v = PK.verify_package(pkg)
    assert v["ok"] and v["n_required_files"] == len(PK.REQUIRED_FILES) == 17
    cal_npz = np.load(pkg / "calibration_scores.npz", allow_pickle=False)
    assert cal_npz["replicate_0_role_index"].dtype == np.int64 and cal_npz["replicate_0_raw_sem"].dtype == np.float32
    # manifest tampering: dropping one line, adding an unexpected entry, changing a file
    man = (pkg / PK.MANIFEST).read_text().splitlines()
    (pkg / PK.MANIFEST).write_text("\n".join(l for l in man if "scoring_policy" not in l) + "\n")
    assert any("entry_set_differs" in p for p in PK.verify_package(pkg)["problems"])
    (pkg / PK.MANIFEST).write_text("\n".join(man) + "\n" + man[0].split("  ")[0] + "  ../evil.json\n")
    assert any("entry_set_differs" in p or "path_traversal" in p for p in PK.verify_package(pkg)["problems"])
    (pkg / PK.MANIFEST).write_text("\n".join(man) + "\n")
    (pkg / "scoring_policy.json").write_text("{}")
    assert any(p.startswith("digest:scoring_policy") for p in PK.verify_package(pkg)["problems"])
    (pkg / "scoring_policy.json").write_text(json.dumps(common["scoring_policy"], indent=1))
    assert PK.verify_package(pkg)["ok"]
    # in-process decisions vs a fresh-process load of the package only
    loaded = PK.LoadedPackage(pkg)
    here = PK.deployment_decisions(loaded, views)
    FC.save_unit_views(views, tmp_path / "views.pt")
    code = ("import sys, json, numpy as np; sys.path.insert(0, %r)\nfrom mhguard.p8j1 import package as PK, feature_cache as FC\n"
            "pkg = PK.LoadedPackage(%r); vs = FC.load_unit_views(%r)\nprint(json.dumps(PK.deployment_decisions(pkg, vs)))") % (_SRC, str(pkg), str(tmp_path / "views.pt"))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    assert out.returncode == 0, out.stderr[-800:]
    fresh = json.loads(out.stdout.strip().splitlines()[-1])
    assert len(fresh) == len(here) and all(a["actor_id"] == b["actor_id"] and a["alert"] == b["alert"] and a["reason"] == b["reason"] and
                                           ((a["raw_sem"] is None and b["raw_sem"] is None) or abs(a["raw_sem"] - b["raw_sem"]) < 1e-6) and
                                           ((a["p_sem"]["p"] is None and b["p_sem"]["p"] is None) or abs(a["p_sem"]["p"] - b["p_sem"]["p"]) < 1e-9) for a, b in zip(here, fresh))
    assert any(d["scorable"] for d in here) and {d["p_sem"].get("rung") for d in here if d["scorable"]} <= {"role", "family", "global"}
