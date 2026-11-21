"""Paired significance tests for the MH-Guard paper (approved by the user on 2026-11-21).
Reads only result files; writes a JSON. Tests are post hoc (not preregistered).
(1) Role-specialized MAS, test set, seed-0 rows (ROC_ROWS_MHCORR_r0.npz): per task (20 test tasks) and attack, the true-positive
    rate at alpha = 5 % (share of malicious agent-rounds with p <= .05) and the within-task AUROC (malicious vs normal agents of the
    attacked episodes, rows pooled over rounds) of MH-Guard and improved BlindGuard; Wilcoxon signed-rank over the 20 tasks, two-sided.
(2) Relaunch study (OUTCOME_DTEST_SCALED.json): exact McNemar test (two-sided binomial on the discordant pairs) over the 40 pairs,
    attacked vs detect-then-relaunch and random relaunch vs detect-then-relaunch, on the primary success criterion."""
import json, sys, numpy as np
from scipy.stats import wilcoxon, binomtest
from sklearn.metrics import roc_auc_score
R = sys.argv[1]; out = sys.argv[2]
E = R + "/results/phase2/p12_dtest/eval_test_20261114T051101Z/"
z = np.load(E + "ROC_ROWS_MHCORR_r0.npz", allow_pickle=True)
unit, task, cond, actor, cp, label = z["unit"], z["task"].astype(int), z["cond"], z["actor"], z["cp"].astype(int), z["label"].astype(int)
FAM = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2": "ROLE", "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECT", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUS"}
res = {"schema": "mhguard-paper-significance-tests-v1", "post_hoc": True, "seed": 0, "n_tasks": None, "detection": {}, "relaunch": {}}
tasks = sorted(set(task[label >= 0]))
res["n_tasks"] = len(tasks)
def per_task(fam_key, pcol, rawcol, metric):
    vals = []
    for t in tasks:
        m = (task == t) & (cond == fam_key)
        if metric == "tpr05":
            mm = m & (label == 1); vals.append(float(np.mean(z[pcol][mm] <= 0.05)))
        else:
            y = label[m]; s = z[rawcol][m]; ok = np.isfinite(s)   # agents without a score (not yet spoken) are excluded from the AUROC
            y, s = y[ok], s[ok]
            vals.append(float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan)
    return np.array(vals)
for fam_key, fam in FAM.items():
    res["detection"][fam] = {}
    for metric in ("tpr05", "auroc"):
        mh = per_task(fam_key, "p_MH", "raw_MH", metric); bg = per_task(fam_key, "p_BG", "raw_BG", metric)
        d = mh - bg
        w = wilcoxon(mh, bg, zero_method="wilcox", alternative="two-sided")
        res["detection"][fam][metric] = {"mh_mean": float(np.nanmean(mh)), "bg_mean": float(np.nanmean(bg)), "mean_diff": float(np.nanmean(d)),
                                          "tasks_mh_higher": int(np.sum(d > 0)), "tasks_bg_higher": int(np.sum(d < 0)), "ties": int(np.sum(d == 0)),
                                          "wilcoxon_W": float(w.statistic), "p_two_sided": float(w.pvalue)}
# mean over the four attacks per task (J-like, without the min term) at 5 %
mh4 = np.mean([per_task(k, "p_MH", "raw_MH", "tpr05") for k in FAM], axis=0); bg4 = np.mean([per_task(k, "p_BG", "raw_BG", "tpr05") for k in FAM], axis=0)
w = wilcoxon(mh4, bg4, zero_method="wilcox", alternative="two-sided")
res["detection"]["mean4_tpr05"] = {"mh_mean": float(mh4.mean()), "bg_mean": float(bg4.mean()), "tasks_mh_higher": int(np.sum(mh4 > bg4)), "wilcoxon_W": float(w.statistic), "p_two_sided": float(w.pvalue)}
# relaunch
rows = json.load(open(R + "/results/phase2/p13_relaunch/scaled_20261114/OUTCOME_DTEST_SCALED.json"))["rows"]
det = {r["base_unit"]: r for r in rows if r["arm"] == "DETECTOR_FLAGGED_SLOTS"}
rnd = {r["base_unit"]: r for r in rows if r["arm"] == "RANDOM_SLOTS_MATCHED_COUNT"}
def mcnemar(pairs):
    b = sum(1 for a, c in pairs if a and not c); c_ = sum(1 for a, c in pairs if (not a) and c)
    p = binomtest(min(b, c_), b + c_, 0.5, alternative="two-sided").pvalue if b + c_ > 0 else 1.0
    return {"n_pairs": len(pairs), "discordant_first_only": b, "discordant_second_only": c_, "p_two_sided_exact": float(p)}
att_vs_rel = [(det[u]["base"]["primary_success"], det[u]["relaunch"]["primary_success"]) for u in det]
rnd_vs_rel = [(rnd[u]["relaunch"]["primary_success"], det[u]["relaunch"]["primary_success"]) for u in det if u in rnd]
res["relaunch"]["attacked_vs_detect_then_relaunch"] = mcnemar(att_vs_rel)
res["relaunch"]["random_vs_detect_then_relaunch"] = mcnemar(rnd_vs_rel)
res["relaunch"]["rates"] = {"attacked": float(np.mean([a for a, _ in att_vs_rel])), "relaunch": float(np.mean([c for _, c in att_vs_rel])), "random": float(np.mean([a for a, _ in rnd_vs_rel]))}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
