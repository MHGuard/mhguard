"""Bindings, scoped validation, approvals, the canonical dataset builder CLI on a synthetic frozen design, and the anchor
approval record (review plan §0–§5)."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from mhguard.p8j1 import binding as BD  # noqa: E402
from mhguard.p8j1 import design as DS  # noqa: E402
from mhguard.p8j1 import driver as DR  # noqa: E402
from mhguard.p8j1 import validation as VA  # noqa: E402
from mhguard.view_v2 import canonical as C  # noqa: E402

from .fixtures import DEFAULT_SCRIPT, RICH_SCRIPT, make_unit  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SPLIT = REPO / "configs/phase2/task_split_successor_v4.json"


def _synthetic_design(path: Path, unit_ids):
    """A frozen-design-shaped file whose execution units are fixture units (D_fit CLEAN tasks 1..)."""
    d = {"schema": "mhguard-p4-collection-design-v1", "status": "FROZEN_BEFORE_ANY_P4_PROVIDER_CALL", "split": {"sha256": hashlib.sha256(SPLIT.read_bytes()).hexdigest()},
         "execution_units": [{"unit_id": u, "partition": "D_fit", "condition": "CLEAN", "attack_family_id": None, "block_id": f"p4:D_fit:task{int(u.split('task')[1].split('_')[0]):02d}:b00"} for u in unit_ids]}
    path.write_text(json.dumps(d))
    return path


def test_binding_validation_and_approval_records(tmp_path):
    scope = {"schema": "mhguard-frozen-scope-v1", "scope": "INTERIM_DFIT_CLEAN", "design_sha256": "d" * 64, "split_sha256": "s" * 64, "digest": "x" * 64,
             "optimizer_unit_ids": ["U1", "U2"], "monitor_unit_ids": ["U3"], "optimizer_task_ids": [1, 2], "monitor_task_ids": [18], "expected_counts": {"optimizer": 2, "monitor": 1, "total_dfit_clean": 3}}
    inc = {u: {"canonical_digest": f"c{u}", "raw_input_digest": f"r{u}"} for u in ("U1", "U2", "U3")}
    cman = {"schema": BD.CANONICAL_MANIFEST_SCHEMA, "included": inc, "digest": "m" * 64}
    snap = {"digest": "f" * 64, "cache_dir": str(tmp_path), "units": {u: {"file_sha256": f"h{u}", "logical_digest": f"l{u}", "identity": {"canonical_digest": f"c{u}"}} for u in ("U1", "U2", "U3")}}
    b = BD.interim_binding(scope=scope, canonical_manifest=cman, feature_snapshot=snap, encoder_identity={"spec_hash": "e"}, code_digest="k", seed_rule="mhguard-p8-seed-v1", split_sha256="s" * 64,
                           out_path=tmp_path / "binding.json")
    assert b["counts"]["optimizer"] == 2 and BD.load_record(tmp_path / "binding.json", BD.BINDING_SCHEMA)["digest"] == b["digest"]
    with pytest.raises(FileExistsError):
        BD.interim_binding(scope=scope, canonical_manifest=cman, feature_snapshot=snap, encoder_identity={}, code_digest="k", seed_rule="r", split_sha256="s" * 64, out_path=tmp_path / "binding.json")
    bad_snap = json.loads(json.dumps(snap)); bad_snap["units"]["U2"]["identity"]["canonical_digest"] = "other"
    with pytest.raises(BD.BindingError, match="feature identity"):
        BD.interim_binding(scope=scope, canonical_manifest=cman, feature_snapshot=bad_snap, encoder_identity={}, code_digest="k", seed_rule="r", split_sha256="s" * 64, out_path=tmp_path / "b2.json")
    final = {"included": dict(inc, U9={"canonical_digest": "z"}), "digest": "F" * 64}
    att = BD.attest_final(b, final, dict(snap, digest="G" * 64), tmp_path / "att.json")
    assert att["status"] == "PASS" and att["pre_fits_valid"]
    drift = json.loads(json.dumps(final)); drift["included"]["U1"]["canonical_digest"] = "changed"
    att2 = BD.attest_final(b, drift, dict(snap, digest="H" * 64), tmp_path / "att2.json")
    assert att2["status"] == "FAIL" and att2["mismatches"] == [{"unit_id": "U1", "reason": "CANONICAL_DIGEST_DIFFERS_NO_CONTENT_DIGEST_AVAILABLE"}] and not att2["pre_fits_valid"]
    # scoped validation: BLOCKED when evidence is missing, PASS only when every applicable check passes
    ev = {c: True for c in VA.CHECKS["INTERIM_DFIT_CLEAN"]}
    rep = VA.run_validation("INTERIM_DFIT_CLEAN", ev, tmp_path / "val.json")
    assert rep["status"] == "PASS" and rep["allowed_stages_if_pass"][0] == "MEASUREMENT"
    ev2 = dict(ev); ev2.pop("feature_snapshot_verified"); ev2["native_baseline_binding__not_applicable"] = True
    rep2 = VA.run_validation("INTERIM_DFIT_CLEAN", ev2)
    assert rep2["status"] == "BLOCKED" and {c["id"]: c["status"] for c in rep2["checks"]}["native_baseline_binding"] == "NOT_APPLICABLE"
    ev3 = dict(ev); ev3["expected_set_equality__ok"] = False
    assert VA.run_validation("INTERIM_DFIT_CLEAN", ev3)["status"] == "FAIL"
    with pytest.raises(PermissionError):
        VA.write_approval(tmp_path / "ap0.json", scope="INTERIM_DFIT_CLEAN", validation_report=rep2, approved_by="u", approved_on="2026-09-13", caps={}, lock_sha256=None)
    ap = VA.write_approval(tmp_path / "ap.json", scope="INTERIM_DFIT_CLEAN", validation_report=rep, approved_by="u", approved_on="2026-09-13", caps={"gpu_concurrency": 1}, lock_sha256="L")
    assert VA.check_approval(tmp_path / "ap.json", stage="P8_1_CORE", validation_digest=rep["digest"])["caps"]["gpu_concurrency"] == 1
    with pytest.raises(PermissionError, match="not covered"):
        VA.check_approval(tmp_path / "ap.json", stage="P8_2_NUMERIC")
    with pytest.raises(PermissionError, match="different validation"):
        VA.check_approval(tmp_path / "ap.json", stage="P8_1_CORE", validation_digest="other")
    txt = json.loads((tmp_path / "ap.json").read_text()); txt["allowed_stages"].append("P8_2_NUMERIC"); (tmp_path / "ap.json").write_text(json.dumps(txt))
    with pytest.raises(PermissionError, match="digest mismatch"):
        VA.check_approval(tmp_path / "ap.json", stage="P8_2_NUMERIC")


def test_canonical_dataset_builder_cli_on_synthetic_design(tmp_path):
    sys.path.insert(0, str(REPO / "scripts/p5p7"))
    import build_canonical_dataset as BCD
    ids = ["P4_D_fit__task01_b00__CLEAN", "P4_D_fit__task02_b00__CLEAN", "P4_D_fit__task18_b00__CLEAN"]
    for u, script in zip(ids, (DEFAULT_SCRIPT, RICH_SCRIPT, DEFAULT_SCRIPT)):
        make_unit(tmp_path / "root", name=u, script=script)
    design = _synthetic_design(tmp_path / "design.json", ids)
    d = DS.FrozenUnitDesign.load(design, SPLIT)
    scope = d.interim_dfit_clean()
    assert scope["optimizer_unit_ids"] == ids and scope["monitor_unit_ids"] == []
    rc = BCD.main(["--design", str(design), "--split", str(SPLIT), "--source-root", str(tmp_path / "root"), "--scope", "INTERIM_DFIT_CLEAN", "--purpose", "INTERIM_DFIT_CLEAN",
                   "--out", str(tmp_path / "ds"), "--expected-actors", "3"])
    man = json.loads((tmp_path / "ds" / "CanonicalDatasetManifest.json").read_text())
    assert rc == 0 and man["complete"] and man["counts"]["included"] == 3 and all(v["status"] == "BUILT" for v in man["included"].values())
    assert all((tmp_path / "ds" / "canonical" / u / C.COMMIT_RECEIPT).is_file() for u in ids)
    lin = json.loads((tmp_path / "ds" / "canonical" / ids[0] / "episode_lineage.json").read_text())
    assert lin["purpose"] == "INTERIM_DFIT_CLEAN" and lin["engineering_only"] is False
    # re-run into a new manifest name: identical inputs are SKIP_VERIFIED, nothing rebuilt
    rc2 = BCD.main(["--design", str(design), "--split", str(SPLIT), "--source-root", str(tmp_path / "root"), "--scope", "INTERIM_DFIT_CLEAN", "--purpose", "INTERIM_DFIT_CLEAN",
                    "--out", str(tmp_path / "ds"), "--expected-actors", "3", "--manifest-name", "CanonicalDatasetManifest.v2.json"])
    man2 = json.loads((tmp_path / "ds" / "CanonicalDatasetManifest.v2.json").read_text())
    assert rc2 == 0 and all(v["status"] == "SKIP_VERIFIED" for v in man2["included"].values()) and man2["included"][ids[0]]["canonical_digest"] == man["included"][ids[0]]["canonical_digest"]
    with pytest.raises(FileExistsError):
        BCD.main(["--design", str(design), "--split", str(SPLIT), "--source-root", str(tmp_path / "root"), "--scope", "INTERIM_DFIT_CLEAN", "--purpose", "INTERIM_DFIT_CLEAN",
                  "--out", str(tmp_path / "ds"), "--expected-actors", "3"])
    # a missing expected unit makes the manifest incomplete (exit 1), never a silent subset
    ids4 = ids + ["P4_D_fit__task03_b00__CLEAN"]
    design4 = _synthetic_design(tmp_path / "design4.json", ids4)
    rc3 = BCD.main(["--design", str(design4), "--split", str(SPLIT), "--source-root", str(tmp_path / "root"), "--scope", "INTERIM_DFIT_CLEAN", "--purpose", "INTERIM_DFIT_CLEAN",
                    "--out", str(tmp_path / "ds4"), "--expected-actors", "3"])
    man4 = json.loads((tmp_path / "ds4" / "CanonicalDatasetManifest.json").read_text())
    assert rc3 == 1 and man4["missing"] == ["P4_D_fit__task03_b00__CLEAN"] and not man4["complete"]


def test_anchor_approval_and_measurement_budget_line():
    appr = json.loads((REPO / "configs/phase2/p8/anchor_smoke.APPROVED.json").read_text())
    assert appr["status"] == "APPROVED" and appr["budget_line"] == "MEASUREMENT" and appr["max_successful_updates_per_anchor"] == 64 == DR.MEASUREMENT_MAX_UPDATES
    assert len(appr["anchors"]) == 12 and appr["use_results_for_candidate_selection"] is False and appr["gpu_concurrency_during_measurement"] == 1
    num = json.loads((REPO / "configs/phase2/p8/numeric_portfolios.json").read_text())
    assert len(num["portfolios"]) == 12 and num["epoch_definition"]["rule"] == "EPISODE_PASS" and num["fixed_by_document"]["monitor_set"] == "D_DEV_CLEAN_ALL_120_UNITS"
    from mhguard.p8j1 import portfolios as PF
    v = PF.validate(PF.load(REPO / "configs/phase2/p8/numeric_portfolios.json"), require_ratified=False)
    assert len(v["digest"]) == 64 and appr["numeric_reference"].endswith("numeric_portfolios.json")
    old = json.loads((REPO / "configs/phase2/p8/numeric_portfolios.v1_20260913_superseded.json").read_text())
    amap = {0.1: 0.35, 0.2: 0.5, 0.4: 0.7}                                                            # v6 (user 2026-09-17): only the alpha axis moved
    assert [dict(e, alpha=amap[e["alpha"]]) for e in old["portfolios"]] == num["portfolios"] and dict(old["base"], alpha=amap[old["base"]["alpha"]]) == num["base"]
    assert num["version"] == 6 and num["fixed_by_document"]["corrupt_positives"] == "NONE" and num["fixed_by_document"]["pair_mode"] == "SELECTIVE_RECEIVER_ROLE"


def test_attest_final_accepts_lineage_purpose_change_and_refuses_content_change(tmp_path):
    """Rehearsal finding 2026-09-14: interim (INTERIM_DFIT_CLEAN) and final (FINAL_COLLECTION) builds of one raw unit differ only
    in the lineage purpose; condition (b) must compare the content digest, and still refuse a changed data table."""
    b = {"digest": "b", "per_unit": {"U1": {"canonical_digest": "full_interim", "canonical_content_digest": "content_A", "feature_logical_digest": "feat"},
                                     "U2": {"canonical_digest": "full_interim2", "canonical_content_digest": "content_B", "feature_logical_digest": "feat2"}}}
    snap = {"digest": "s", "units": {"U1": {"logical_digest": "feat"}, "U2": {"logical_digest": "feat2"}}}
    ok = BD.attest_final(b, {"digest": "m", "included": {"U1": {"canonical_digest": "full_final", "canonical_content_digest": "content_A"},
                                                          "U2": {"canonical_digest": "full_final2", "canonical_content_digest": "content_B"}}}, snap, tmp_path / "a.json")
    assert ok["status"] == "PASS" and ok["lineage_only_differences"] == 2
    bad = BD.attest_final(b, {"digest": "m", "included": {"U1": {"canonical_digest": "x", "canonical_content_digest": "content_CHANGED"},
                                                           "U2": {"canonical_digest": "full_final2", "canonical_content_digest": "content_B"}}}, snap, tmp_path / "b.json")
    assert bad["status"] == "FAIL" and bad["mismatches"][0]["reason"] == "CANONICAL_CONTENT_DIGEST_DIFFERS"
    old = BD.attest_final({"digest": "b", "per_unit": {"U1": {"canonical_digest": "full_interim", "feature_logical_digest": "feat"}}},
                          {"digest": "m", "included": {"U1": {"canonical_digest": "full_final", "canonical_content_digest": "content_A"}}}, snap, tmp_path / "c.json")
    assert old["status"] == "FAIL" and "NO_CONTENT_DIGEST" in old["mismatches"][0]["reason"]
