#!/usr/bin/env python
"""Validation set v2 (user decision 2026-10-13): the P4 D_dev Role-confusion v1 units are replaced by the P11 Role-confusion v2 + targeted
units; everything else (D_fit, D_calibration, D_dev clean / truth-exclusion / selective-distortion / collusion units, the OOF fold map, the
D_fit binding and banks) is unchanged.  Builds, under --out:
  canonical/   symlinks to the kept P4 canonical unit dirs + the P11 canonical unit dirs
  views/       symlinks to the kept P4 feature files + the P11 feature files (same encoder spec / view builder, cache seeded from cache_full)
  label_dataset_v2.json, DDEV_FeatureDatasetManifest.json (frozen over the new D_dev unit list), FULL_V2.json (descriptor like FULL.json)
Requires MHGUARD_ROLE_FAMILY_ID=ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2 (metric version 2).  No provider call."""
import argparse, json, os, sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1 import feature_cache as FC, labels as LB, selector as SF

ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--full-search", required=True); ap.add_argument("--p11-manifest", required=True, help="CanonicalDatasetManifest_P11.json")
ap.add_argument("--p11-features", required=True, help="P11 features dir (holds views/ and FeatureDatasetManifest.json)"); ap.add_argument("--out", required=True); a = ap.parse_args()
assert SF.ROLE_FAMILY_ID == SF.ROLE_FAMILY_V2, "set MHGUARD_ROLE_FAMILY_ID=ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2"
full = json.loads(Path(a.full_search).read_text()); out = Path(a.out); (out / "canonical").mkdir(parents=True, exist_ok=True); (out / "views").mkdir(exist_ok=True)
labels_old = LB.LabelDataset.from_json(Path(full["label_dataset_path"])); man11 = json.loads(Path(a.p11_manifest).read_text())
old_root = Path(full["canonical_root"]); old_views = Path(FC.load_snapshot(Path(full["full_snapshot_path"]))["cache_dir"]); p11_root = Path(man11["canonical_root"]); p11_views = Path(a.p11_features) / "views"
keep = [u for u in labels_old.units if labels_old.condition(u) != SF.ROLE_FAMILY_V1]; dropped = [u for u in labels_old.units if labels_old.condition(u) == SF.ROLE_FAMILY_V1]
p11 = sorted(man11["included"])
def link(dst: Path, src: Path):
    if dst.is_symlink() or dst.exists():
        if os.path.realpath(dst) == os.path.realpath(src): return
        raise FileExistsError(f"{dst} exists and points elsewhere")
    dst.symlink_to(src.resolve())
for u in keep:
    link(out / "canonical" / u, old_root / u); link(out / "views" / f"{u}.pt", old_views / f"{u}.pt")
for u in p11:
    link(out / "canonical" / u, p11_root / u); link(out / "views" / f"{u}.pt", p11_views / f"{u}.pt")
units = sorted(keep + p11)
labels = LB.build_label_dataset(out / "canonical", units, out_path=out / "label_dataset_v2.json", meta={"scope": "FULL_V2", "replaced": {"dropped": SF.ROLE_FAMILY_V1, "added": SF.ROLE_FAMILY_V2, "n_dropped": len(dropped), "n_added": len(p11)}, "metric_version": SF.METRIC_VERSION})
ddev_old = list(full["ddev_unit_ids"]); ddev_new = sorted([u for u in ddev_old if u not in set(dropped)] + p11)
snap_path = out / "DDEV_FeatureDatasetManifest.json"
if snap_path.exists(): snap_path.unlink()
dsnap = FC.freeze_feature_snapshot(out / "views", ddev_new, snap_path, scope="FULL_SEARCH_DDEV", extra={"full_snapshot_digest": full["full_snapshot_digest"], "p11_feature_manifest": str(Path(a.p11_features) / "FeatureDatasetManifest.json")})
desc = dict(full); desc.update({"schema": "mhguard-p8-full-search-descriptor-v1", "engineering": False, "metric_version": SF.METRIC_VERSION, "role_family_id": SF.ROLE_FAMILY_V2, "derived_from": a.full_search,
                                "label_dataset_path": str((out / "label_dataset_v2.json").resolve()), "label_dataset_digest": labels.digest(), "ddev_snapshot_path": str(snap_path.resolve()), "ddev_snapshot_digest": dsnap["digest"],
                                "canonical_root": str((out / "canonical").resolve()), "ddev_unit_ids": ddev_new, "p11_manifest_path": str(Path(a.p11_manifest).resolve()), "p11_manifest_digest": man11["digest"],
                                "validation_path": None, "validation_digest": None, "attestation_path": None, "attestation_status": "NOT_RUN_FOR_V2_DERIVED_SET"})
(out / "FULL_V2.json").write_text(json.dumps(desc, indent=1))
print(json.dumps({"units_total": len(units), "dropped_v1": len(dropped), "added_v2": len(p11), "ddev_units": len(ddev_new), "counts": labels.counts(), "label_digest": labels.digest()[:16], "snapshot_digest": dsnap["digest"][:16]}, indent=1))
