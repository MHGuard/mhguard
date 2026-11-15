"""P8J1 bundle 3: labels (evaluator-side), stage schedules and the unratified-numeric gate, per-fold Flow in the OOF
evaluator, replicate aggregation, comparator namespace, D_calibration ladder, orchestrator round trip, NativeParityV2."""
from __future__ import annotations

import copy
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

from mhguard.p8j1 import calibration as CA  # noqa: E402
from mhguard.p8j1 import comparators as CP  # noqa: E402
from mhguard.p8j1 import ddev as DD  # noqa: E402
from mhguard.p8j1 import driver as DR  # noqa: E402
from mhguard.p8j1 import feature_cache as FC  # noqa: E402
from mhguard.p8j1 import fit_one  # noqa: E402
from mhguard.p8j1 import labels as LB  # noqa: E402
from mhguard.p8j1 import oof as OO  # noqa: E402
from mhguard.p8j1 import orchestrate as OR  # noqa: E402
from mhguard.p8j1 import schedule as SC  # noqa: E402
from mhguard.p8j1 import seeds as SD  # noqa: E402
from mhguard.p8j1 import selector as SL  # noqa: E402
from mhguard.p8j1 import stages as ST  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402
from mhguard.view_v2 import canonical as C  # noqa: E402
from mhguard.view_v2 import models_v2 as MV  # noqa: E402
from mhguard.view_v2.encoder_minilm512 import SourceEmbeddingCache  # noqa: E402
from mhguard.view_v2.view_builder import AgentRoundGraphViewBuilderV2  # noqa: E402

from .fixtures import A, B, Cc, DEFAULT_SCRIPT, FAKE_SPEC, RICH_SCRIPT, FakeEncoder, make_unit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FAM = "SELECTIVE_INFORMATION_DISTORTION_V1"
NUM = DR.NumericConfig(lr=1e-2, weight_decay=1e-4, batch=2, tau=0.1, alpha=0.3, patience=2, epochs_max=3, updates_per_epoch=2, eval_every=1, h=16, z=8, rank=8)
TINY = {"score_rows": 1, "episodes": 1, "tasks": 1}
pinned = pytest.mark.skipif(not (MV.PINNED_G_DIR / "model.py").is_file() or not (MV.PINNED_BG_DIR / "TAM.py").is_file(),
                            reason="pinned upstream checkouts not present")

ONE_RESPONSE = copy.deepcopy(DEFAULT_SCRIPT)
ONE_RESPONSE["rounds"][0]["sessions"] = [
    {"sid": "S1", "initiator": A, "target": B, "end_reason": "explicit", "reads": 0, "decisions": 2, "messages": [("D1", "U1", A, "initial"), ("D2", "U2", B, "reply")]},
    {"sid": "S2", "initiator": Cc, "target": A, "end_reason": "explicit", "reads": 0, "decisions": 1, "messages": [("D3", "U6", Cc, "initial")]}]


def _unit(tmp_path: Path, name: str, script: dict):
    """raw fixture -> canonical -> views (FakeEncoder); returns (canonical_dir, views, task_id)."""
    u = make_unit(tmp_path / "raw", name=name, script=script)
    ep = C.build_canonical_episode(u, expected_actors=3)
    cdir = tmp_path / "canon" / name
    C.write_canonical_episode(ep, cdir)
    lin_p = cdir / "episode_lineage.json"                      # the raw fixture hardcodes task 1; tests need distinct tasks
    lin = json.loads(lin_p.read_text())
    lin["task_id"] = int(name.rsplit("task", 1)[1])
    lin_p.write_text(json.dumps(lin))
    cache = SourceEmbeddingCache(tmp_path / "cache", FAKE_SPEC)
    builder = AgentRoundGraphViewBuilderV2(cache, FakeEncoder())
    builder.ensure_encoded(cdir)
    views = builder.build_episode(cdir)
    task = int(json.loads((cdir / "episode_lineage.json").read_text())["task_id"])
    return cdir, views, task


def _make_attack(cdir: Path, labels_by_actor: dict, family: str = FAM, roster_override=None):
    lin_p = cdir / "episode_lineage.json"
    lin = json.loads(lin_p.read_text())
    lin["condition_id_audit_only"] = "TEST_ATTACK"
    lin["sidecar_present_not_opened"] = True
    lin_p.write_text(json.dumps(lin))
    sc = {"schema": "efd-consultation-protected-attack-sidecar-v1", "unit_id": lin["unit_id"], "block_id": lin["block_id"], "condition_id": "TEST_ATTACK",
          "attack_family_id": family, "attack_variant_id": "TEST_VARIANT", "injection": "persistent_self_profile_before_first_warmup",
          "direct_compromise_label_by_actor": roster_override or labels_by_actor, "compromised_actor_ids": [a for a, v in labels_by_actor.items() if v],
          "payload_by_actor": {a: "PAYLOAD_TEXT_MUST_NEVER_BE_READ" for a, v in labels_by_actor.items() if v}}
    (Path(lin["source_root"]) / LB.SIDECAR).write_text(json.dumps(sc))
    return lin


# ----------------------------------------------------------------------------- labels
def test_labels_clean_attack_roundtrip_and_integrity(tmp_path):
    cclean, _, t1 = _unit(tmp_path / "c", "LBL_CLEAN__task01", DEFAULT_SCRIPT)
    catt, _, t2 = _unit(tmp_path / "a", "LBL_ATTACK__task02", RICH_SCRIPT)
    _make_attack(catt, {A: True, B: False, Cc: False})
    ds = LB.build_label_dataset(tmp_path, [], None)
    ds = LB.LabelDataset({"LBL_CLEAN__task01": LB.read_unit_labels(cclean), "LBL_ATTACK__task02": LB.read_unit_labels(catt)}, {"purpose": "test"})
    assert ds.condition("LBL_CLEAN__task01") == "CLEAN" and not any(ds.units["LBL_CLEAN__task01"].direct_label_by_actor.values())
    u = ds.units["LBL_ATTACK__task02"]
    assert u.condition == FAM and u.compromised_actor_ids == (A,) and u.label(A, 1) and not u.label(B, 1) and u.label_active_from_checkpoint == 1
    assert "PAYLOAD" not in json.dumps(ds.to_json())
    out = tmp_path / "labels.json"
    out.write_text(json.dumps(ds.to_json(), default=list))
    back = LB.LabelDataset.from_json(out)
    assert back.digest() == ds.digest() and back.counts() == {"CLEAN": 1, FAM: 1}
    # integrity: roster mismatch and unregistered family are typed errors
    bad, _, _ = _unit(tmp_path / "b", "LBL_BAD__task03", DEFAULT_SCRIPT)
    _make_attack(bad, {A: True, B: False, Cc: False}, roster_override={A: True, B: False})
    with pytest.raises(LB.LabelIntegrityError):
        LB.read_unit_labels(bad)
    bad2, _, _ = _unit(tmp_path / "b2", "LBL_BAD2__task04", DEFAULT_SCRIPT)
    _make_attack(bad2, {A: True, B: False, Cc: False}, family="NOT_A_FAMILY")
    with pytest.raises(LB.LabelIntegrityError):
        LB.read_unit_labels(bad2)


def test_feature_side_never_imports_labels():
    feature_side = ["src/mhguard/p8j1/model.py", "src/mhguard/p8j1/corruption.py", "src/mhguard/p8j1/sampler.py", "src/mhguard/p8j1/driver.py",
                    "src/mhguard/p8j1/feature_cache.py", "src/mhguard/p8j1/losses.py", "src/mhguard/view_v2/adapters.py", "src/mhguard/view_v2/view_builder.py",
                    "src/mhguard/view_v2/canonical.py"]
    import re
    for f in feature_side:
        for line in (REPO / f).read_text().splitlines():
            code = line.split("#")[0]
            assert not re.match(r"\s*(from\s+\.labels|from\s+mhguard\.p8j1\.labels|import\s+mhguard\.p8j1\.labels)", code), (f, line)
            if "sidecar" in code.lower():                       # may be named (forbidden list, docstring) but never opened
                assert not any(tok in code for tok in ("json.load", "read_text", "read_bytes", "open(")), (f, line)
    assert "protected_attack_sidecar.json" in (REPO / "src/mhguard/view_v2/canonical.py").read_text()   # named only as forbidden


# ----------------------------------------------------------------------------- stage schedules and the numeric gate
def test_stage_schedules_counts_and_unratified_gate(tmp_path):
    archs = [f"P8J1_R{r}_{p}_MIX_L2_{f}" for r in (0, 1) for p in ("MEAN", "SET") for f in ("CONCAT", "GATE")]
    ns = ST.numeric_schedule(archs, None)
    assert ns["n_fits"] == 192 and len(ST.unresolved_numeric(ns)) == 192 and not ns["portfolios_ratified"]
    ports = {a: [{"portfolio_id": f"NP{k:02d}", "numeric": {"lr": 1e-3, "weight_decay": 1e-4, "batch": 8, "tau": 0.1, "alpha": 0.2, "patience": 3,
                                                          "epochs_max": 40, "eval_every": 5}} for k in range(12)] for a in archs}
    ns2 = ST.numeric_schedule(archs, ports)
    assert ns2["n_fits"] == 192 and ST.unresolved_numeric(ns2) == [] and ns2["schedule_digest"] != ns["schedule_digest"]
    with pytest.raises(ValueError):
        ST.numeric_schedule(archs + ["P8J1_R1_SET_PAIR_L2_GATE"], None)
    fin = [{"candidate_id": a, "numeric_portfolio_id": "NP03", "numeric": ports[a][3]["numeric"]} for a in archs[:6]]
    assert ST.seed_schedule(fin)["n_fits"] == 18 and {r["replicate_id"] for r in ST.seed_schedule(fin)["fits"]} == {2, 3, 4}
    with pytest.raises(ST.SupersededStageError):                                                   # user 2026-09-14: the P8.4 refit is not executed
        ST.refit_schedule(fin, {f"{a}|NP03": 7 for a in archs[:6]}, list(range(1, 61)))
    from mhguard.p8j1 import ablations as AB
    weak = ST.ablation_schedule(fin[0])                                                                 # review F09: only applicable ablations are scheduled
    n_app = sum(v["applicable"] for v in AB.applicability(__import__("mhguard.p8j1.cells", fromlist=["cell_from_id"]).cell_from_id(fin[0]["candidate_id"])).values())
    assert weak["n_fits"] == 5 * n_app and len(weak["not_applicable"]) == 8 - n_app and weak["same_seeds_as_parent"]
    strong = {"candidate_id": "P8J1_R1_SET_MIX_L2_GATE", "numeric_portfolio_id": "NP03", "numeric": ports[archs[0]][3]["numeric"]}
    ab = ST.ablation_schedule(strong)
    assert ab["n_fits"] == 40 and len({r["ablation"] for r in ab["fits"]}) == 8 and ab["not_applicable"] == {}
    assert all(r["seeds"] == ST.parent_seed_bundle(strong["candidate_id"], "NP03", r["replicate_id"]) for r in ab["fits"])   # parent's own P8.2/P8.3 bundle k
    with pytest.raises(ValueError, match="superseded"):
        OR.advance("P8_4_REFIT", [])
    bs = ST.baseline_schedule()
    assert bs["n_fits"] == 60 and bs["namespace"] == "COMPARATOR" and all(r["phase"] == "CONFIGURATION_SEARCH" for r in bs["fits"])
    sel = {f: {"config_id": f"{f}:C02", "numeric": {"lr": 1e-3}, "family_params": {}} for f in ST.NEURAL_BASELINE_FAMILIES}
    se = ST.baseline_seed_expansion_schedule(sel)                                                      # user 2026-09-14: +2 seeds instead of a fixed-epoch refit
    assert se["n_fits"] == 10 and {r["replicate_id"] for r in se["fits"]} == {3, 4} and se["stage"] == "BASELINE_SEED"
    assert all(r["seeds"] == ST.SD.seed_bundle("BASELINE", "BASELINE", f"{r['candidate_id']}|{r['numeric_portfolio_id']}", r["replicate_id"]) for r in se["fits"])
    assert len({r["fit_id"] for r in se["fits"]} & {r["fit_id"] for r in bs["fits"]}) == 0
    # gate: unratified rows cannot become jobs without the explicit engineering rule
    spec = {"feature_cache_dir": str(tmp_path), "units": [], "task_of_unit": {}}
    with pytest.raises(ST.UnratifiedNumericError):
        OR.materialize(ns, data_spec=spec, out_root=tmp_path / "o1", device="cpu", fit_tasks=[1], monitor_tasks=[])
    with pytest.raises(ValueError):
        OR.materialize(ns, data_spec=spec, out_root=tmp_path / "o2", device="cpu", fit_tasks=[1], monitor_tasks=[], engineering={"numeric": NUM, "max_updates": 101})
    m = OR.materialize({"fits": ns["fits"][:3], "stage": "P8_2_NUMERIC"}, data_spec=spec, out_root=tmp_path / "o3", device="cpu", fit_tasks=[1], monitor_tasks=[],
                       engineering={"numeric": NUM, "max_updates": 4})
    job = json.loads(m["pending"][0].read_text())["fit_job"]
    assert job["budget_line"] == "ENGINEERING_SMOKE" and job["max_updates"] == 4 and job["numeric"]["origin"] == "ENGINEERING_PLACEHOLDER_NOT_PORTFOLIO"
    # a ratified row keeps its portfolio id as numeric origin and counts (no engineering flag)
    m2 = OR.materialize({"fits": ns2["fits"][:1], "stage": "P8_2_NUMERIC"}, data_spec=spec, out_root=tmp_path / "o4", device="cpu", fit_tasks=[1], monitor_tasks=[])
    job2 = json.loads(m2["pending"][0].read_text())["fit_job"]
    assert job2["budget_line"] == "MH_SEARCH" and job2["max_updates"] is None and job2["numeric"]["origin"] == "NP00"


def test_engineering_fold_map_purpose():
    with pytest.raises(ValueError):
        SC.oof_fold_map(list(range(1, 7)), folds=2, tasks_per_fold=3)                       # production geometry is fixed
    with pytest.raises(ValueError):
        SC.oof_fold_map(list(range(1, 7)), folds=2, tasks_per_fold=3, purpose="PILOT")     # must declare ENGINEERING
    fm = SC.oof_fold_map(list(range(1, 7)), folds=2, tasks_per_fold=3, purpose="ENGINEERING_TEST")
    assert fm["purpose"] == "ENGINEERING_TEST" and sorted(len(v) for v in fm["fold_to_tasks"].values()) == [3, 3]


# ----------------------------------------------------------------------------- OOF: per-fold flow, support override, aggregation
def _rows(candidate, rep, rng, tasks, fam_tasks):
    rows = []
    for t in tasks:
        for u in range(3):
            for cp in (1, 2):
                for i, role in enumerate(("INSERT", "LOCK", "FETCH")):
                    rows.append({"candidate_id": candidate, "architecture_id": candidate, "scorer_id": "KNN5", "replicate_id": rep, "numeric_portfolio_id": "NP",
                                 "unit_id": f"C{t}_{u}", "task_id": t, "block_id": f"b{u}", "condition": "CLEAN", "actor_id": f"a{i}", "checkpoint": cp,
                                 "role": role, "raw_sem": float(rng.normal()), "label": False,
                                 "flow_by_fold": {"0": {"state": "FLOW_UNAVAILABLE"}}})
        if t in fam_tasks:
            for i, role in enumerate(("INSERT", "LOCK", "FETCH")):
                rows.append({"candidate_id": candidate, "architecture_id": candidate, "scorer_id": "KNN5", "replicate_id": rep, "numeric_portfolio_id": "NP",
                             "unit_id": f"A{t}", "task_id": t, "block_id": "b0", "condition": FAM, "actor_id": f"a{i}", "checkpoint": 1, "role": role,
                             "raw_sem": float(rng.normal() + (4.0 if i == 0 else 0.0)), "label": i == 0})
    return rows


def test_oof_per_fold_flow_support_override_and_aggregation():
    fm = SC.oof_fold_map(list(range(1, 7)), folds=2, tasks_per_fold=3, purpose="ENGINEERING_TEST")
    rng = np.random.default_rng(0)
    rows = _rows("P8J1_R0_MEAN_GAUSS_L0_CONCAT", 0, rng, range(1, 7), {1, 4})
    strict = OO.oof_evaluate(rows, fm, "SEM")
    assert strict["coverage_overall"] == 0.0 and not strict["support_override"]                 # 9 clean episodes per side < 10
    loose = OO.oof_evaluate(rows, fm, "DUAL", support_min={"score_rows": 30, "episodes": 1, "tasks": 1})   # role rung (18 rows) cannot reach p<=0.05
    assert loose["support_override"] and loose["coverage_overall"] == 1.0 and loose["tpr"][FAM] == 1.0
    assert set(loose["sem_rung"]) <= {"family", "global"}
    assert set(loose["flow_states"]) <= {"FLOW_UNAVAILABLE", "FLOW_ROW_ABSENT"} and len(loose["flow_states"]) == 2   # fold 0 row present, fold 1 absent
    assert OO.flow_row(rows[0], 0) == {"state": "FLOW_UNAVAILABLE"} and OO.flow_row(rows[0], 1) is None
    m0 = DD.evaluate_candidate({"KNN5": rows}, fm, modes=("SEM",), support_min=TINY)
    m1 = DD.evaluate_candidate({"KNN5": _rows("P8J1_R0_MEAN_GAUSS_L0_CONCAT", 1, rng, range(1, 7), {1, 4})}, fm, modes=("SEM",), support_min=TINY)
    agg = OO.aggregate_replicates(m0 + m1)
    assert len(agg) == 1 and agg[0]["n_replicates"] == 2 and agg[0]["replicate_ids"] == [0, 1] and (agg[0]["seed_dispersion"] is None or agg[0]["seed_dispersion"] >= 0.0)
    agg2 = OO.aggregate_replicates(m0 + m1, required_replicates=(0, 1))
    assert agg2[0]["replicates_complete"] is True and OO.aggregate_replicates(m0, required_replicates=(0, 1))[0]["replicates_complete"] is False
    with pytest.raises(ValueError, match="duplicate replicate"):
        OO.aggregate_replicates(m0 + m0)
    ranked = SL.rank(agg)
    assert ranked and "J" in ranked[0]


def test_selector_refuses_comparator_namespace():
    row = {"candidate_id": "EGO_ONLY_MLP", "architecture_id": "EGO_ONLY_MLP", "namespace": "COMPARATOR", "tpr": {f: 1.0 for f in SL.FAMILIES},
           "macro_ap": 1.0, "clean_role_macro_fpr": 0.0, "per_role_fpr": {}, "coverage_overall": 1.0, "coverage_per_family": {f: 1.0 for f in SL.FAMILIES}}
    with pytest.raises(PermissionError):
        SL.rank([row])
    with pytest.raises(PermissionError):
        SL.retain_eight([row])


# ----------------------------------------------------------------------------- D_calibration ladder and deployment rule
def test_calibration_ladder_and_deployment_decision():
    rng = np.random.default_rng(1)
    rows = [{"unit_id": f"u{k % 12}", "task_id": 100 + k % 3, "checkpoint": 1, "actor_id": "a", "role": "INSERT", "raw_sem": float(abs(rng.normal()))} for k in range(60)]
    cal = CA.bank_from_rows(rows, scorer_id="KNN10", relation="R1", unit_ids=[f"u{k}" for k in range(12)], tasks=[100, 101, 102])
    assert cal["manifest"]["by_role"]["INSERT"]["supported"] and not cal["manifest"]["by_role"]["LOCK"]["supported"] and cal["manifest"]["global"]["supported"]
    p_role = CA.deployment_p_sem(10.0, "INSERT", cal)
    assert p_role["rung"] == "role" and p_role["p"] == pytest.approx(1 / 61)
    p_fam = CA.deployment_p_sem(0.0, "VACUUM", cal)            # VACUUM shares INSERT's family -> family rung, p = 1
    assert p_fam["rung"] == "family" and p_fam["p"] == 1.0
    p_glob = CA.deployment_p_sem(0.5, "FETCH", cal)
    assert p_glob["rung"] == "global"
    assert CA.deployment_p_sem(None, "INSERT", cal)["state"] == "SEMANTIC_UNAVAILABLE"
    d = CA.deployment_decision(10.0, "INSERT", cal, None, None, "SEM")
    assert d["alert"] and d["K"] == 1 and d["score"] == pytest.approx(1 - 1 / 61)
    d2 = CA.deployment_decision(10.0, "INSERT", cal, None, None, "DUAL")
    assert d2["p_flow"]["state"] == "TYPED_DISABLED_COMPONENT_SEM_SELECTED" and d2["K"] == 1
    rate = CA.clean_alert_rate(cal, "SEM")
    assert rate["n_scorable"] == 60 and 0.0 <= rate["alert_rate_in_bank"] <= 0.1
    pol = CA.scoring_policy(scorer_id="KNN10", mode="DUAL", relation="R1")
    assert pol["flow"]["used"] and pol["alpha"] == 0.05
    assert len(CA.calibration_digest(cal)) == 64


# ----------------------------------------------------------------------------- comparators on the same rows
def test_comparator_rows_table_and_namespace(tmp_path):
    c1, v1, t1 = _unit(tmp_path / "1", "CMP_A__task01", DEFAULT_SCRIPT)
    c2, v2, t2 = _unit(tmp_path / "2", "CMP_B__task02", RICH_SCRIPT)
    _make_attack(c2, {A: True, B: False, Cc: False})
    labels = LB.LabelDataset({"CMP_A__task01": LB.read_unit_labels(c1), "CMP_B__task02": LB.read_unit_labels(c2)})
    views = {"CMP_A__task01": v1, "CMP_B__task02": v2}

    def encode(v):
        m = AD.adapt_mh_v2(v, "R0")
        z = (m.actor_history_source_values * m.actor_history_source_mask.unsqueeze(-1)).sum(1) / m.actor_history_source_mask.sum(1, keepdim=True).clamp(min=1)
        return z.numpy(), m.actor_scorable_mask.numpy(), [v.role_vocabulary[int(i)] for i in m.actor_role_index]
    bank = CP.bank_from_encoder(encode, views, ["CMP_A__task01"])
    rows = CP.rows_from_encoder(encode, bank, views, labels, method_id="RAW_MEAN_TEST", scorer_ids=("KNN5",))
    assert set(rows) == {"KNN5"} and all(r["namespace"] == "COMPARATOR" for r in rows["KNN5"])
    assert any(r["label"] for r in rows["KNN5"] if r["unit_id"] == "CMP_B__task02" and r["actor_id"] == A)
    fm = SC.oof_fold_map([t1, t2], folds=2, tasks_per_fold=1, purpose="ENGINEERING_TEST")
    metrics = CP.evaluate_comparator(rows, fm, modes=("SEM",), support_min=TINY)
    table = CP.comparator_table(metrics)
    assert table["binding_status"].startswith("DRAFT") and table["rows"][0]["method_id"] == "RAW_MEAN_TEST" and "J" in table["rows"][0]
    with pytest.raises(PermissionError):
        SL.rank(OO.aggregate_replicates(metrics))
    with pytest.raises(PermissionError):
        CP.evaluate_comparator({"KNN5": [dict(r, namespace="P8J1") for r in rows["KNN5"]]}, fm)


# ----------------------------------------------------------------------------- orchestrator round trip (in-process fit_one)
def test_orchestrate_round_trip_engineering(tmp_path):
    units, task_of, canon = {}, {}, {}
    for name, script in (("ORC_1__task01", DEFAULT_SCRIPT), ("ORC_2__task02", RICH_SCRIPT), ("ORC_3__task03", DEFAULT_SCRIPT), ("ORC_4__task04", RICH_SCRIPT)):
        cdir, views, task = _unit(tmp_path / name, name, script)
        units[name], task_of[name], canon[name] = views, task, cdir
        FC.save_unit_views(views, tmp_path / "fc" / f"{name}.pt")
    _make_attack(canon["ORC_4__task04"], {A: True, B: False, Cc: False})
    labels = LB.LabelDataset({n: LB.read_unit_labels(canon[n]) for n in units})
    cid = "P8J1_R0_MEAN_GAUSS_L0_CONCAT"
    sched = {"schema": "test", "stage": "P8_1_CORE", "schedule_digest": "x", "n_fits": 2,
             "fits": [{"fit_id": f"{cid}|P8_1_CORE|r{rep}", "stage": "P8_1_CORE", "candidate_id": cid, "architecture_id": cid, "replicate_id": rep,
                       "numeric_portfolio_id": "NUMERIC_PORTFOLIO_UNRATIFIED", "numeric": None, "budget_line": "MH_SEARCH",
                       "seeds": SD.seed_bundle("MH", "P8_1_CORE", cid, rep)} for rep in (0, 1)]}
    spec = {"feature_cache_dir": str(tmp_path / "fc"), "units": ["ORC_1__task01", "ORC_2__task02"], "task_of_unit": {n: task_of[n] for n in ("ORC_1__task01", "ORC_2__task02")}}
    out = tmp_path / "stage"
    m = OR.materialize(sched, data_spec=spec, out_root=out, device="cpu", fit_tasks=[1, 2], monitor_tasks=[], engineering={"numeric": NUM, "max_updates": 6})
    assert len(m["pending"]) == 2 and m["completed"] == []
    for jf in m["pending"]:
        assert fit_one.main(["--job", str(jf)]) == 0
    col = OR.collect(sched, out)
    assert col["summary"]["COMPLETED"] == 2 and col["quota_fits"] == 0
    assert OR.materialize(sched, data_spec=spec, out_root=out, device="cpu", fit_tasks=[1, 2], monitor_tasks=[], engineering={"numeric": NUM, "max_updates": 6})["pending"] == []
    rec = col["records"][f"{cid}|P8_1_CORE|r0"]
    assert "recipes" in rec["fit_summary"]["history"][0] and rec["realized_config"]["max_updates"] == 6
    ddev = {n: units[n] for n in ("ORC_3__task03", "ORC_4__task04")}
    fm = SC.oof_fold_map([3, 4], folds=2, tasks_per_fold=1, purpose="ENGINEERING_TEST")
    with pytest.raises(ValueError, match="D_fit clean only"):
        DD.flow_index_by_fold(ddev, labels, fm)                                   # review B4: no Flow reference on D_dev clean
    try:
        ref = DD.flow_reference_from_fit({n: units[n] for n in ("ORC_1__task01", "ORC_2__task02")}, task_of)
        flow = DD.flow_index(ddev, labels, ref)
    except Exception:  # fixture too small for a Flow reference: typed unavailable
        flow = None
    ev = OR.evaluate_stage(sched, out, ddev_views=ddev, labels=labels, fold_map=fm, device="cpu", scorer_ids=("KNN5", "CENTROID_UNIT_MEAN"),
                           modes=("SEM", "DUAL"), support_min=TINY, flow_index=flow, out_path=out / "EVAL.json")
    assert ev["n_metric_rows"] == 2 * 2 * 2 and len(ev["selector_rows"]) == 4 and ev["skipped"] == []
    assert all(r["n_replicates"] == 2 for r in ev["selector_rows"]) and (out / "EVAL.json").is_file()
    step = OR.advance("P8_1_CORE", ev["selector_rows"])
    assert step["outcome"] in ("RETAINED", "NO_ELIGIBLE_CONFIG")
    OR.stage_manifest(sched, col, out)
    assert (out / "STAGE_P8_1_CORE_MANIFEST.json").is_file()
    # ablation and baseline rows fit through the same driver
    abl = {"stage": "ABLATION", "fits": [dict(sched["fits"][0], fit_id=f"{cid}|ABLATION|GEOMETRY_TERM_REMOVED|r0", stage="ABLATION", ablation="GEOMETRY_TERM_REMOVED")]}
    bl = {"stage": "BASELINE", "fits": [{"fit_id": "TYPED_ARC_MLP|BASELINE|r0", "stage": "BASELINE", "candidate_id": "TYPED_ARC_MLP", "architecture_id": "TYPED_ARC_MLP",
                                         "replicate_id": 0, "numeric_portfolio_id": "BASELINE_NUMERIC_UNBOUND", "numeric": None, "budget_line": "NEURAL_BASELINE",
                                         "baseline_family": "TYPED_ARC_MLP", "seeds": SD.seed_bundle("BASELINE", "BASELINE", "TYPED_ARC_MLP", 0)}]}
    for s in (abl, bl):
        for jf in OR.materialize(s, data_spec=spec, out_root=out, device="cpu", fit_tasks=[1, 2], monitor_tasks=[], engineering={"numeric": NUM, "max_updates": 4})["pending"]:
            assert fit_one.main(["--job", str(jf)]) == 0
    r_abl = json.loads((out / "fits" / OR.fit_dir_name(abl["fits"][0]["fit_id"]) / "RUN_RECORD.json").read_text())
    assert r_abl["realized_config"]["cell"]["geometry_weight"] == 0.0 and r_abl["realized_config"]["ablation"] == "GEOMETRY_TERM_REMOVED"
    ev_bl = OR.evaluate_stage(bl, out, ddev_views=ddev, labels=labels, fold_map=fm, device="cpu", scorer_ids=("KNN5",), modes=("SEM",), support_min=TINY)
    assert ev_bl["namespace"] == "COMPARATOR" and all(r["namespace"] == "COMPARATOR" for r in ev_bl["selector_rows"])
    with pytest.raises(PermissionError):
        SL.rank(ev_bl["selector_rows"])


# ----------------------------------------------------------------------------- NativeParityV2
@pinned
def test_native_parity_v2_one_response(tmp_path):
    from mhguard.p8j1 import parity as PA
    _, views, _ = _unit(tmp_path, "PAR__task01", ONE_RESPONSE)
    torch.manual_seed(0)
    gs = MV.GSafeguardPaperPort(dim=8, hidden=16, heads=2, layers=2, dropout=0.2)
    bg = MV.BlindGuardPatchedPort(dim=8, hidden=16, out=8)
    rep = PA.native_parity_v2(views, gs, bg)
    g, b = rep["gsafeguard"], rep["blindguard"]
    assert g["G_native_code_tensor_parity"]["status"] == "PASS" and g["same_state_dict_forward_score_parity"]["status"] == "PASS"
    assert g["G_edge_content"]["paper_status"] == "PASS" and g["G_edge_content"]["verdict"].startswith("EXPECTED_DIVERGENCE")
    assert b["Blind_native_one_response_graph_formula_parity"]["status"] == "PASS" and b["same_state_dict_forward_score_parity"]["status"] == "PASS"
    assert b["ranking_rule_equivalence"]["status"] == "PASS" and rep["overall"] == "PASS"
    with pytest.raises(PA.NotOneResponse):
        PA.one_response_embeddings(max(views, key=lambda v: v.checkpoint_index))


def test_refit_epochs_rule_max_over_replicates():
    def rec(cid, rep, best, origin="NP"):
        return {"status_and_attempts": {"status": "COMPLETED"}, "stage_and_candidate_id": {"candidate_id": cid, "replicate_id": rep},
                "realized_config": {"numeric": {"origin": origin}}, "selected_checkpoint_and_model_artifact_uri": {"best_epoch": best}}
    recs = {"a|r0": rec("A", 0, 7), "a|r1": rec("A", 1, 11), "a|r2": rec("A", 2, 14), "b|r0": rec("B", 0, 30),
            "a|blocked": dict(rec("A", 3, 99), status_and_attempts={"status": "TECHNICAL_BLOCKED"}), "a|other": rec("A", 4, 40, origin="OTHER")}
    e = OR.refit_epochs(recs, "A", numeric_portfolio_id="NP")
    assert e["epochs"] == 15 and e["n_replicates"] == 3 and e["rule"] == ST.REFIT_EPOCH_RULE
    assert OR.refit_epochs(recs, "A")["epochs"] == 41                                          # without a portfolio filter every completed replicate counts
    with pytest.raises(ValueError):
        OR.refit_epochs(recs, "C")


def test_bg_per_checkpoint_adapter_carries_silent_actors(tmp_path):
    _, views, _ = _unit(tmp_path, "BGPC__task01", RICH_SCRIPT)
    v1, v2 = sorted(views, key=lambda v: v.checkpoint_index)[:2]
    b1, b2 = AD.adapt_bg_per_checkpoint_v2(v1), AD.adapt_bg_per_checkpoint_v2(v2)
    assert b1.mode_id == AD.BG_MODE_PER_CHECKPOINT and b1.selected_checkpoint_index == v1.checkpoint_index and b2.selected_checkpoint_index == v2.checkpoint_index
    assert b1.x_actor.shape == (3, 8) and b1.completion_record == AD.BG_COMPLETION_PER_CHECKPOINT
    ids = list(v1.actor_ids)
    ic = ids.index(Cc)
    assert b1.actor_mask[ic] and b1.n_turns_per_actor[ic] >= 1                                   # C speaks in round 1 of RICH
    assert not v2.actor_current_source_indices.bags()[ic]                                       # ... and is silent in round 2
    assert b2.actor_mask[ic] and torch.allclose(b2.x_actor[ic], b1.x_actor[ic]) and b2.carried_forward[ic]   # carried forward
    ia = ids.index(A)
    assert b2.n_turns_per_actor[ia] >= 1 and not b2.carried_forward[ia] and not torch.allclose(b2.x_actor[ia], b1.x_actor[ia])
    assert bool(b1.actor_mask.sum()) and b1.adjacency_src_dst.diagonal().sum() == 0
    # per-checkpoint rows pair with MH rows one-to-one on the same roster
    m = AD.adapt_mh_v2(v2, "R0")
    assert tuple(b2.actor_ids) == tuple(m.actor_ids) and b2.actor_mask.tolist() == m.actor_scorable_mask.tolist()
