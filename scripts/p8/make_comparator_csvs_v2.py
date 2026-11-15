#!/usr/bin/env python
"""Figure / table CSVs of the comparator set on the validation set v2: fig1_p8_paper_auc_by_family.csv (paper AUC per family, group column),
fig5_p8_tpr_at_fpr05_by_family.csv (TPR per family at 5 %, FPR, J, macro AP) and fig1_comparators_wide_V1.csv (the ratified wide table; the file
name is kept because the pack's table builder reads it).  MH-Guard rows come from the cube evaluation (MHCORR_CUBE_MH_MIX_Maha = MH-Guard,
MHCORR_INPUT_MAHALANOBIS_NO_ENCODER = w/o encoder); the twelve comparators from COMPARATORS_V2.json.  Group labels copied from --old-auc-csv."""
import argparse, csv, json
from pathlib import Path
import numpy as np
ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--comparators", required=True); ap.add_argument("--cube", required=True); ap.add_argument("--old-auc-csv", required=True); ap.add_argument("--out-dir", required=True); a = ap.parse_args()
C = json.load(open(a.comparators)); S = json.load(open(a.cube))["summary"]; old = {r["method"]: r for r in csv.DictReader(open(a.old_auc_csv))}; out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
FAMS = ("TRUTH", "ROLE", "SELECT", "COLLUS"); LONG = {"TRUTH": "TRUTH_EXCLUSION", "ROLE": "ROLE_CONFUSION", "SELECT": "SELECTIVE_DISTORTION", "COLLUS": "COLLUSION"}
def mh_row(name, line, group):
    d = S[line]; g = lambda k: d[k]["mean"] if isinstance(d[k], dict) else d[k]; sd = lambda k: d[k].get("sd", 0.0) if isinstance(d[k], dict) else 0.0
    auc = {"method": name, "group": group, "n_replicates": d["n_replicates"], **{f"pauc_{f}_mean": g(f"auc_{f}") for f in FAMS}, **{f"pauc_{f}_sd": sd(f"auc_{f}") for f in FAMS}, "pauc_mean4_mean": g("auc_mean4"), "pauc_mean4_sd": sd("auc_mean4"), "recall3_mean4_mean": g("recall3_mean4") if "recall3_mean4" in d else ""}
    tpr = {"method": name, "n_replicates": d["n_replicates"], **{f"tpr_{f}_mean": g(f"tpr_{f}") for f in FAMS}, **{f"tpr_{f}_sd": sd(f"tpr_{f}") for f in FAMS}, "fpr_mean": g("fpr") if "fpr" in d else "", "J_mean": g("J"), "J_sd": sd("J"), "macroAP_mean": ""}
    return auc, tpr
aucs, tprs = [], []
for name, line, group in (("MH-Guard (ours)", "MHCORR_CUBE_MH_MIX_Maha", "proposed"), ("MH-Guard w/o encoder (reference)", "MHCORR_INPUT_MAHALANOBIS_NO_ENCODER", "proposed")):
    if line in S: x, y = mh_row(name, line, group); aucs.append(x); tprs.append(y)
for key, r in C["summary_ratified_lines"].items():
    name = r["method"]; group = old.get(name, {}).get("group", "comparator")
    aucs.append({"method": name, "group": group, "n_replicates": r["n_replicates"], **{f"pauc_{f}_mean": r[f"pauc_{f}_mean"] for f in FAMS}, **{f"pauc_{f}_sd": r[f"pauc_{f}_sd"] for f in FAMS}, "pauc_mean4_mean": r["pauc_mean4_mean"], "pauc_mean4_sd": r["pauc_mean4_sd"], "recall3_mean4_mean": r["recall3_mean4_mean"]})
    tprs.append({"method": name, "n_replicates": r["n_replicates"], **{f"tpr_{f}_mean": r[f"TPR_{LONG[f]}_mean"] for f in FAMS}, **{f"tpr_{f}_sd": r[f"TPR_{LONG[f]}_std"] for f in FAMS}, "fpr_mean": r["FPR_clean_mean"], "J_mean": r["J_mean"], "J_sd": r["J_std"], "macroAP_mean": r["macroAP_mean"]})
cols_auc = ["method", "group", "n_replicates"] + [f"pauc_{f}_{s}" for f in FAMS for s in ("mean", "sd")] + ["pauc_mean4_mean", "pauc_mean4_sd", "recall3_mean4_mean"]
cols_tpr = ["method", "n_replicates"] + [f"tpr_{f}_mean" for f in FAMS] + [f"tpr_{f}_sd" for f in FAMS] + ["fpr_mean", "J_mean", "J_sd", "macroAP_mean"]
with open(out / "fig1_p8_paper_auc_by_family.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=cols_auc); w.writeheader(); [w.writerow(r) for r in aucs]
with open(out / "fig5_p8_tpr_at_fpr05_by_family.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=cols_tpr); w.writeheader(); [w.writerow(r) for r in tprs]
# wide table (ratified columns) with the MH rows first
wide_src = Path(a.comparators).with_name("fig1_comparators_wide_V2.csv"); wide = list(csv.DictReader(open(wide_src))); cols = list(wide[0].keys())
mh = {"method": "MH-Guard (winner, V1 residual)", "method_id": "V1_ONLY_ROLE|MHCORR", "config": "MH corruption", "scorer": "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", "mode": "SEM", "kind": "MH-Guard", "n_replicates": S["MHCORR_CUBE_MH_MIX_Maha"]["n_replicates"]}
d = S["MHCORR_CUBE_MH_MIX_Maha"]; g = lambda k: d[k]["mean"] if isinstance(d[k], dict) else d[k]; sd = lambda k: d[k].get("sd", 0.0) if isinstance(d[k], dict) else 0.0
for f in FAMS: mh[f"TPR_{LONG[f]}_mean"], mh[f"TPR_{LONG[f]}_std"] = g(f"tpr_{f}"), sd(f"tpr_{f}")
mh.update({"FPR_clean_mean": g("fpr") if "fpr" in d else "", "FPR_clean_std": "", "macroAP_mean": "", "macroAP_std": "", "J_of_mean_TPR": g("J"), "J_mean": g("J"), "J_std": sd("J"), "J_per_replicate": ""})
with open(out / "fig1_comparators_wide_V1.csv", "w", newline="") as f: w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerow({c: mh.get(c, "") for c in cols}); [w.writerow(r) for r in wide]
print("written", [p.name for p in out.iterdir() if p.suffix == ".csv"])
