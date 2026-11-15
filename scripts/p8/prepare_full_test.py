#!/usr/bin/env python
"""Test-set descriptor FULL_TEST.json (D_test protocol, PREREG_DTEST_20261020 §3): evaluation units = the P12 D_test units (canonical +
feature views from the P12 builds), fixed calibration pool = D_calibration clean (100) + D_dev clean (120) of the validation descriptor
(tasks <= 80), single-fold map (every D_test task held out at once; the pool calibrates), label dataset over evaluation + pool units.
Builds, under --out:  canonical/ and views/ symlinks, label_dataset_test.json, DTEST_FeatureDatasetManifest.json (evaluation snapshot;
also stored under the descriptor key ddev_snapshot_path so the ratified evaluators read it unchanged), CALPOOL_FeatureDatasetManifest.json,
fixed_pool_fold_map.json, FULL_TEST.json.  --rehearsal (ENGINEERING, no sealed data): evaluation = the validation D_dev units, pool =
D_calibration only, to exercise the single-fold code path before the opening.  Requires MHGUARD_ROLE_FAMILY_ID=...V2.  No provider call."""
import argparse, hashlib, json, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1 import feature_cache as FC, labels as LB, schedule as SCH, selector as SF
from mhguard.p8j1.labels import CLEAN

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--full-search", required=True, help="validation descriptor FULL_V2.json (pool units, bindings, banks)")
ap.add_argument("--p12-manifest", action="append", default=[], help="CanonicalDatasetManifest_P12_*.json (repeatable; order matches --p12-features)")
ap.add_argument("--p12-features", action="append", default=[], help="P12 features dir holding views/ and FeatureDatasetManifest.json (repeatable)")
ap.add_argument("--out", required=True); ap.add_argument("--rehearsal", action="store_true"); ap.add_argument("--release", default=str(REPO / "configs/phase2/task_split_v4_test_release.json"))
ap.add_argument("--prereg", default=str(REPO / "docs/prereg/PREREG_DTEST_20261020.md"))
a = ap.parse_args()
assert SF.ROLE_FAMILY_ID == SF.ROLE_FAMILY_V2, "set MHGUARD_ROLE_FAMILY_ID=ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2"
full = json.loads(Path(a.full_search).read_text()); out = Path(a.out); (out / "canonical").mkdir(parents=True, exist_ok=True); (out / "views").mkdir(exist_ok=True)
labels_v2 = LB.LabelDataset.from_json(Path(full["label_dataset_path"]))
v2_root = Path(full["canonical_root"]); v2_views = Path(FC.load_snapshot(Path(full["ddev_snapshot_path"]))["cache_dir"]); dcal_views = Path(FC.load_snapshot(Path(full["dcal_snapshot_path"]))["cache_dir"])
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def link(dst: Path, src: Path):
    if dst.is_symlink() or dst.exists():
        if os.path.realpath(dst) == os.path.realpath(src): return
        raise FileExistsError(f"{dst} exists and points elsewhere")
    dst.symlink_to(src.resolve())


dcal = sorted(full["dcal_unit_ids"]); ddev_clean = sorted(u for u in full["ddev_unit_ids"] if labels_v2.condition(u) == CLEAN)
pool = dcal if a.rehearsal else sorted(dcal + ddev_clean)
for u in dcal:
    link(out / "canonical" / u, v2_root / u); link(out / "views" / f"{u}.pt", dcal_views / f"{u}.pt")
if a.rehearsal:
    eval_units = sorted(full["ddev_unit_ids"]); p12 = []
    for u in eval_units:
        link(out / "canonical" / u, v2_root / u); link(out / "views" / f"{u}.pt", v2_views / f"{u}.pt")
    release = None; partition = "D_dev_REHEARSAL"; purpose = "ENGINEERING_FIXED_POOL_REHEARSAL_DDEV_EVAL_DCAL_POOL"
else:
    for u in ddev_clean:
        link(out / "canonical" / u, v2_root / u); link(out / "views" / f"{u}.pt", v2_views / f"{u}.pt")
    if len(a.p12_manifest) != len(a.p12_features) or not a.p12_manifest: ap.error("--p12-manifest and --p12-features are required (one pair per P12 design) unless --rehearsal")
    eval_units, p12 = [], []
    for mp, fp in zip(a.p12_manifest, a.p12_features):
        man = json.loads(Path(mp).read_text()); fman = json.loads((Path(fp) / "FeatureDatasetManifest.json").read_text())
        units = sorted(man["included"]); root = Path(man["canonical_root"]); vdir = Path(fp) / "views"
        for u in units:
            link(out / "canonical" / u, root / u); link(out / "views" / f"{u}.pt", vdir / f"{u}.pt")
        eval_units += units; p12.append({"manifest_path": str(Path(mp).resolve()), "manifest_digest": man["digest"], "feature_manifest_digest": fman.get("digest"), "n_units": len(units), "missing": man.get("missing"), "failed": list((man.get("failed") or {}).keys())})
    eval_units = sorted(eval_units)
    release = json.loads(Path(a.release).read_text()); partition = "D_test"; purpose = SCH.FIXED_POOL_PURPOSE
    if any(not u.startswith("P12_D_test__") for u in eval_units): raise SystemExit("evaluation units must be P12 D_test units")
labels = LB.build_label_dataset(out / "canonical", sorted(set(eval_units + pool)), out_path=out / "label_dataset_test.json",
                                meta={"scope": "FULL_TEST" if not a.rehearsal else "ENGINEERING_REHEARSAL", "evaluation_partition": partition, "calibration_pool": {"dcal": len(dcal), "ddev_clean": (0 if a.rehearsal else len(ddev_clean))},
                                      "role_family_id": SF.ROLE_FAMILY_V2, "metric_version": SF.METRIC_VERSION})
eval_tasks = sorted({labels.task(u) for u in eval_units}); pool_tasks = sorted({labels.task(u) for u in pool})
if set(eval_tasks) & set(pool_tasks): raise SystemExit(f"pool tasks overlap evaluation tasks: {sorted(set(eval_tasks) & set(pool_tasks))}")
for p in (out / "DTEST_FeatureDatasetManifest.json", out / "CALPOOL_FeatureDatasetManifest.json"):
    if p.exists(): p.unlink()
esnap = FC.freeze_feature_snapshot(out / "views", eval_units, out / "DTEST_FeatureDatasetManifest.json", scope=("DTEST_EVALUATION" if not a.rehearsal else "ENGINEERING_REHEARSAL_EVALUATION"), extra={"evaluation_partition": partition, "p12": p12})
csnap = FC.freeze_feature_snapshot(out / "views", pool, out / "CALPOOL_FeatureDatasetManifest.json", scope="FIXED_CALIBRATION_POOL", extra={"pool": "D_calibration clean" + ("" if a.rehearsal else " + D_dev clean"), "tasks": pool_tasks})
fm = SCH.fixed_pool_fold_map(eval_tasks, pool_tasks, purpose=purpose); (out / "fixed_pool_fold_map.json").write_text(json.dumps(fm, indent=1))
desc = dict(full); desc.update({
    "schema": "mhguard-p8-full-search-descriptor-v1", "engineering": bool(a.rehearsal), "metric_version": SF.METRIC_VERSION, "role_family_id": SF.ROLE_FAMILY_V2, "derived_from": str(Path(a.full_search).resolve()),
    "evaluation_partition": partition, "evaluation_unit_ids": eval_units, "evaluation_task_ids": eval_tasks, "evaluation_snapshot_path": str((out / "DTEST_FeatureDatasetManifest.json").resolve()), "evaluation_snapshot_digest": esnap["digest"],
    "ddev_unit_ids": eval_units, "ddev_snapshot_path": str((out / "DTEST_FeatureDatasetManifest.json").resolve()), "ddev_snapshot_digest": esnap["digest"],   # aliases read by the ratified evaluators
    "calibration_snapshot_path": str((out / "CALPOOL_FeatureDatasetManifest.json").resolve()), "calibration_snapshot_digest": csnap["digest"], "calibration_pool_unit_ids": pool, "calibration_pool_task_ids": pool_tasks,
    "calibration_protocol": {"id": "FIXED_POOL_SINGLE_FOLD_V1", "pool": ("D_calibration clean (100)" if a.rehearsal else "D_calibration clean (100) + D_dev clean (120)"), "folds": 1, "note": "calibration rows are never decided; evaluated tasks never calibrate"},
    "fold_map_path": str((out / "fixed_pool_fold_map.json").resolve()), "fold_map_digest": fm["digest"], "label_dataset_path": str((out / "label_dataset_test.json").resolve()), "label_dataset_digest": labels.digest(),
    "canonical_root": str((out / "canonical").resolve()), "p12_manifests": p12, "test_release": ({"path": str(Path(a.release).resolve()), "sha256": sha(a.release), "release_id": release.get("release_id")} if release else None),
    "prereg": ({"path": str(Path(a.prereg).resolve()), "sha256": sha(a.prereg)} if Path(a.prereg).is_file() else None),
    "validation_path": None, "validation_digest": None, "attestation_path": None, "attestation_status": "NOT_RUN_FOR_TEST_DESCRIPTOR"})
name = "FULL_TEST_REHEARSAL.json" if a.rehearsal else "FULL_TEST.json"; (out / name).write_text(json.dumps(desc, indent=1))
print(json.dumps({"descriptor": str(out / name), "evaluation_units": len(eval_units), "evaluation_tasks": eval_tasks, "pool_units": len(pool), "pool_tasks": pool_tasks, "counts": labels.counts(), "label_digest": labels.digest()[:16], "fold_map_digest": fm["digest"][:16]}, indent=1))
