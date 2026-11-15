#!/usr/bin/env python
"""FULL_SEARCH preparation after the attack collection closes (runner gap 1).

Inputs: the FULL-scope CanonicalDatasetManifest (all 1,900 units, purpose FINAL_COLLECTION), its FeatureDatasetManifest
(new cache snapshot), the InterimDfitCleanBinding. Produces, in --out:
  label_dataset_v1.json      evaluator-side labels from the protected sidecars (build_label_dataset)
  ATTESTATION.json           interim clean subset == final collection subset (condition b)
  DDEV_FeatureDatasetManifest.json   immutable snapshot restricted to the D_dev units
  VALIDATION_FULL.json       scoped ValidationReport (FULL_SEARCH)
  FULL.json                  descriptor read by run_p8_stage evaluate / comparators / package (approval path filled by the user)
--engineering: pilot rehearsal mode (explicit D_dev unit list and an ENGINEERING fold map; design-count checks NOT_APPLICABLE).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

from mhguard.p8j1 import binding as BD  # noqa: E402
from mhguard.p8j1 import design as DS  # noqa: E402
from mhguard.p8j1 import feature_cache as FC  # noqa: E402
from mhguard.p8j1 import labels as LB  # noqa: E402
from mhguard.p8j1 import schedule as SCH  # noqa: E402
from mhguard.p8j1 import validation as VA  # noqa: E402
from mhguard.p8j1.selector import FAMILIES  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-manifest", required=True); ap.add_argument("--full-features", required=True); ap.add_argument("--interim-binding", required=True)
    ap.add_argument("--design", default=str(REPO / "configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json")); ap.add_argument("--split", default=str(REPO / "configs/phase2/task_split_successor_v4.json"))
    ap.add_argument("--test-summary", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--engineering", action="store_true"); ap.add_argument("--engineering-ddev-units", default=None, help="JSON list of unit ids used as D_dev in rehearsal")
    ap.add_argument("--engineering-folds", type=int, default=2); ap.add_argument("--engineering-tasks-per-fold", type=int, default=3)
    ap.add_argument("--engineering-g-family", default=None, help="ENGINEERING only: attack family that stands in for the main family in G's supervised rehearsal fit")
    ap.add_argument("--g-monitor-block-fraction", type=float, default=0.1, help="fraction of D_fit blocks (clean + main-family members) held out as G's supervised monitor")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    man = json.loads(Path(a.full_manifest).read_text()); snap = FC.load_snapshot(Path(a.full_features))
    binding = BD.load_record(Path(a.interim_binding), BD.BINDING_SCHEMA)
    croot = Path(man["canonical_root"])
    units = sorted(man["included"])
    labels = LB.build_label_dataset(croot, units, out / "label_dataset_v1.json", {"purpose": "FULL_SEARCH" if not a.engineering else "ENGINEERING_REHEARSAL", "canonical_manifest_digest": man["digest"]})
    att = BD.attest_final(binding, man, snap, out / "ATTESTATION.json")
    tests = json.loads(Path(a.test_summary).read_text()); names = set(tests.get("tests") or [])
    if a.engineering_g_family and not a.engineering:
        ap.error("--engineering-g-family requires --engineering")
    gfam = a.engineering_g_family or DS.MAIN_FAMILY
    if a.engineering:
        ddev_units = json.loads(Path(a.engineering_ddev_units).read_text()) if a.engineering_ddev_units else [u for u in units if labels.condition(u) != LB.CLEAN or u not in binding["optimizer_unit_ids"]]
        ddev_tasks = sorted({labels.task(u) for u in ddev_units})
        fm = SCH.oof_fold_map(ddev_tasks, folds=a.engineering_folds, tasks_per_fold=a.engineering_tasks_per_fold, purpose="ENGINEERING_FULL_REHEARSAL")
        dfit_main = [u for u in units if labels.condition(u) == gfam and u not in ddev_units]
        expected = None
    else:
        design = DS.FrozenUnitDesign.load(Path(a.design), Path(a.split))
        fs = design.full_search()
        ddev_units, dfit_main = fs["ddev_unit_ids"], fs["dfit_main_family_unit_ids"]
        fm = SCH.oof_fold_map(fs["ddev_task_ids"])
        expected = fs["expected_counts"]
    dsnap = FC.freeze_feature_snapshot(Path(snap["cache_dir"]), ddev_units, out / "DDEV_FeatureDatasetManifest.json", scope="FULL_SEARCH_DDEV", extra={"full_snapshot_digest": snap["digest"]})
    # D_calibration units (opened only at P8.6, but their snapshot identity is frozen now) and G's held-out monitor blocks
    dcal_units = [] if a.engineering else design.calibration()["dcal_clean_unit_ids"]
    dcal_snap = FC.freeze_feature_snapshot(Path(snap["cache_dir"]), dcal_units, out / "DCAL_FeatureDatasetManifest.json", scope="CALIBRATION_AND_PACKAGE", extra={"full_snapshot_digest": snap["digest"]}) if dcal_units else None
    import random as _random
    blocks = sorted({labels.block(u) for u in binding["optimizer_unit_ids"] if u in labels})
    rng = _random.Random(20260903)
    held = set(rng.sample(blocks, max(1, int(round(a.g_monitor_block_fraction * len(blocks))))))
    g_monitor_units = sorted(u for u in units if labels.block(u) in held and labels.condition(u) in (LB.CLEAN, gfam) and (u in binding["optimizer_unit_ids"] or u in dfit_main))
    (out / "ddev_oof_fold_map.json").write_text(json.dumps(fm, indent=1))
    counts = labels.counts()
    ev = {}
    ev["interim_subset_equality"] = {"attestation_digest": att["digest"], "mismatches": len(att["mismatches"])}; ev["interim_subset_equality__ok"] = att["status"] == "PASS"
    ev["label_dataset_bound"] = {"digest": labels.digest(), "counts": counts}; ev["label_dataset_bound__ok"] = labels.digest() is not None and all(u in labels for u in ddev_units)
    fam_counts = {f: sum(1 for u in ddev_units if labels.condition(u) == f) for f in FAMILIES}
    clean_ddev = sum(1 for u in ddev_units if labels.condition(u) == LB.CLEAN)
    ev["ddev_four_family_completeness"] = {"per_family": fam_counts, "clean": clean_ddev, "expected": expected}
    if expected is None:
        ev["ddev_four_family_completeness__not_applicable"] = True
    else:
        ev["ddev_four_family_completeness__ok"] = all(fam_counts[f] == expected["ddev_per_family"].get(f) for f in FAMILIES) and clean_ddev == expected["ddev_clean"] and len(dfit_main) == expected["dfit_main"]
    for cid, tname in (("metric_selector_regression", "test_selector_rules"), ("flow_reference_policy", "test_orchestrate_round_trip_engineering"),
                       ("comparator_row_policy", "test_bg_per_checkpoint_adapter_carries_silent_actors"), ("g_supervised_admission", "test_gs_admission_and_truth_free_score_path")):
        ev[cid] = {"test": tname}; ev[cid + "__ok"] = tname in names and tests.get("failed") == 0
    rep = VA.run_validation("FULL_SEARCH", ev, out / "VALIDATION_FULL.json")
    full = {"schema": "mhguard-p8-full-search-descriptor-v1", "engineering": a.engineering, "validation_path": str((out / "VALIDATION_FULL.json").resolve()), "validation_digest": rep["digest"],
            "approval_path": str((out / "APPROVAL_FULL.json").resolve()), "label_dataset_path": str((out / "label_dataset_v1.json").resolve()), "label_dataset_digest": labels.digest(),
            "ddev_snapshot_path": str((out / "DDEV_FeatureDatasetManifest.json").resolve()), "ddev_snapshot_digest": dsnap["digest"], "fold_map_path": str((out / "ddev_oof_fold_map.json").resolve()),
            "full_manifest_path": str(Path(a.full_manifest).resolve()), "full_manifest_digest": man["digest"], "full_snapshot_path": str(Path(a.full_features).resolve()),
            "full_snapshot_digest": snap["digest"], "canonical_root": str(croot.resolve()), "attestation_path": str((out / "ATTESTATION.json").resolve()), "attestation_status": att["status"],
            "ddev_unit_ids": ddev_units, "dfit_main_family_unit_ids": dfit_main, "interim_binding_path": str(Path(a.interim_binding).resolve()),
            "dcal_unit_ids": dcal_units, "dcal_snapshot_path": (str((out / "DCAL_FeatureDatasetManifest.json").resolve()) if dcal_snap else None),
            "g_monitor_unit_ids": g_monitor_units, "g_monitor_block_fraction": a.g_monitor_block_fraction, "g_monitor_rule": "HELD_OUT_D_FIT_BLOCKS_CLEAN_AND_MAIN_FAMILY_NEVER_IN_G_OPTIMIZER", "g_supervised_family": gfam,
            "g_supervised_family_is_engineering_stand_in": gfam != DS.MAIN_FAMILY}
    (out / "FULL.json").write_text(json.dumps(full, indent=1))
    print(json.dumps({"validation": rep["status"], "failed": [c["id"] for c in rep["checks"] if c["status"] == "FAIL"], "labels": counts, "attestation": att["status"], "ddev_units": len(ddev_units), "dfit_main": len(dfit_main)}))
    return 0 if rep["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
