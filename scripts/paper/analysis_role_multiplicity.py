#!/usr/bin/env python
"""Does BlindGuard's graph-relative score rank an agent higher (more anomalous) when its role is held by one agent than when the same
role is held by two? (user feedback 2026-11-15 on Sec. 3.1 (ii): the claim needs an analysis by role multiplicity.)
Inputs (read-only): the seed-0 ROC rows of corrected BlindGuard and MH-Guard (raw_BG, p_MH) on the validation set
(results/phase2/p11_role_confusion_v2_targeted/eval_v3/ROC_ROWS_MHCORR_r0.npz) and on the test set
(results/phase2/p12_dtest/eval_test_20261114T051101Z/ROC_ROWS_MHCORR_r0.npz); unit -> block_id from the label datasets; block -> role of
each agent from the collection designs (P4_COLLECTION_DESIGN_V1.json; P12_DTEST_{P4FAM,RCV2}_DTEST_V1_DESIGN.json). In every block three
roles are held by two agents and two roles by one agent. Rank 1 = highest BlindGuard score of the 8 agents at that round. Exploratory (E4),
one seed. Run from the repo root: python -I analysis_blindguard_role_multiplicity_20261115.py"""
import json, collections, sys, numpy as np
SETS = {
 "validation": dict(npz="results/phase2/p11_role_confusion_v2_targeted/eval_v3/ROC_ROWS_MHCORR_r0.npz",
                    labels="results/phase2/p11_role_confusion_v2_targeted/full_v2/label_dataset_v2.json",
                    designs=["configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json"]),
 "test": dict(npz="results/phase2/p12_dtest/eval_test_20261114T051101Z/ROC_ROWS_MHCORR_r0.npz",
              labels="results/phase2/p12_dtest/dataset_20261114T051101Z/full_test/label_dataset_test.json",
              designs=["configs/phase2/p12_dtest/P12_DTEST_P4FAM_DTEST_V1_DESIGN.json", "configs/phase2/p12_dtest/P12_DTEST_RCV2_DTEST_V1_DESIGN.json"]),
}
ROLES = ["FETCH", "REDUNDANT_INDEX", "INSERT", "LOCK", "VACUUM"]
out = {}
for name, cfg in SETS.items():
    z = np.load(cfg["npz"], allow_pickle=True); lab = json.load(open(cfg["labels"]))["units"]
    roles = {}
    for d in cfg["designs"]:
        for b in json.load(open(d))["blocks"]: roles[b["block_id"]] = b["actual_role_by_actor"]
    unit, cond, actor, cp, label, rawBG, pMH = z["unit"], z["cond"], z["actor"], z["cp"], z["label"], z["raw_BG"], z["p_MH"]
    idx = collections.defaultdict(list)
    for i in range(len(unit)): idx[(str(unit[i]), int(cp[i]))].append(i)
    # accumulators keyed by (multiplicity) and by (role, multiplicity)
    rk_clean = collections.defaultdict(list); fl_clean = collections.defaultdict(list); mh_clean = collections.defaultdict(list)
    rk_unc = collections.defaultdict(list); fl_unc = collections.defaultdict(list); rk_mal = collections.defaultdict(list); fl_mal = collections.defaultdict(list)
    rk_role_clean = collections.defaultdict(list); fl_role_clean = collections.defaultdict(list)
    n_groups = collections.Counter(); skipped = 0
    for (u, c), ii in idx.items():
        blk = lab[u]["block_id"]
        if blk not in roles: skipped += 1; continue
        rb = roles[blk]; ii = np.array(ii)
        ok = np.isfinite(rawBG[ii]); ii = ii[ok]
        if len(ii) < 2: continue
        order = ii[np.argsort(-rawBG[ii])]; rk = {int(i): r + 1 for r, i in enumerate(order.tolist())}; top3 = set(order[:3].tolist())
        mult_of_role = collections.Counter(rb.values())
        clean = str(cond[ii[0]]) == "CLEAN"; n_groups["CLEAN" if clean else "ATTACKED"] += 1
        for i in ii:
            r = rb[str(actor[i])]; m = mult_of_role[r]; key = f"held_by_{m}"
            if clean:
                rk_clean[key].append(rk[int(i)]); fl_clean[key].append(int(i) in top3); mh_clean[key].append(bool(pMH[i] <= 0.05))
                rk_role_clean[(r, m)].append(rk[int(i)]); fl_role_clean[(r, m)].append(int(i) in top3)
            elif bool(label[i]):
                rk_mal[key].append(rk[int(i)]); fl_mal[key].append(int(i) in top3)
            else:
                rk_unc[key].append(rk[int(i)]); fl_unc[key].append(int(i) in top3)
    def stat(d): return {k: {"mean_rank": float(np.mean(v)), "n": len(v)} for k, v in sorted(d.items())}
    def rate(d): return {k: {"rate": float(np.mean(v)), "n": len(v)} for k, v in sorted(d.items())}
    res = {"rounds": dict(n_groups), "rounds_without_role_map": skipped,
           "normal_episodes": {"blindguard_mean_rank_by_multiplicity": stat(rk_clean), "blindguard_fixed_count_flag_rate_by_multiplicity": rate(fl_clean),
                               "mh_guard_false_alarm_rate_5pct_by_multiplicity": rate(mh_clean),
                               "blindguard_mean_rank_by_role_and_multiplicity": {f"{r}|held_by_{m}": {"mean_rank": float(np.mean(v)), "flag_rate": float(np.mean(fl_role_clean[(r, m)])), "n": len(v)} for (r, m), v in sorted(rk_role_clean.items())}},
           "attacked_episodes": {"uncompromised_mean_rank_by_multiplicity": stat(rk_unc), "uncompromised_flag_rate_by_multiplicity": rate(fl_unc),
                                 "malicious_mean_rank_by_multiplicity": stat(rk_mal), "malicious_flag_rate_by_multiplicity": rate(fl_mal)}}
    # within-role contrast: for each role, singleton minus doubled mean rank (negative = singleton ranked more anomalous)
    res["normal_episodes"]["within_role_rank_difference_single_minus_double"] = {r: float(np.mean(rk_role_clean[(r, 1)]) - np.mean(rk_role_clean[(r, 2)])) for r in ROLES if (r, 1) in rk_role_clean and (r, 2) in rk_role_clean}
    out[name] = res
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else "analysis_blindguard_role_multiplicity_20261115.json", "w"), indent=1)
