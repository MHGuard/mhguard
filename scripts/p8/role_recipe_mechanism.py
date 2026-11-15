#!/usr/bin/env python
"""Why does the ROLE recipe transfer to real attacks?  Evaluator-side, D_dev, no training, no provider call (2026-10-10).
Per D_dev row (actor x checkpoint): input-space role bank scores to EVERY role centroid (shared whitening) -> own-role score s_in, the
margin m = s_own - min_{other} s_other (negative = the row sits closer to another role's centroid than to its own) and the LDA posterior
P(own role); scores under three encoders (ROLE-only, GAUSS-only, MIX = V1) with their own banks.  Summaries: role-likeness of clean vs attack
rows; rescue of input-hidden attacker rows by each encoder as a function of the margin; rank correlation between each encoder's extra push
(log score ratio vs input) and the margin; composition of the clean false alarms."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from corruption_overlap_evidence import Encoder  # noqa: E402
from overlap_oof_diagnostic import whitener  # noqa: E402
from mhguard.p8j1 import alignment as AL, binding as BD, feature_cache as FC, labels as LB  # noqa: E402
from mhguard.p8j1.labels import CLEAN  # noqa: E402
SHORT = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH", __import__("os").environ.get("MHGUARD_ROLE_FAMILY_ID", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1"): "ROLE", "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECT", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUS"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", required=True); ap.add_argument("--fit-dirs", nargs=3, required=True, help="ROLE-only, GAUSS-only, MIX fit dirs (replicate 0)")
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", required=True); a = ap.parse_args(argv); d = 384
    full = json.loads(Path(a.full_search).read_text()); labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"])); snap = FC.load_snapshot(Path(full["ddev_snapshot_path"]))
    views = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA); fit = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in list(b["optimizer_unit_ids"])[:600]}
    bank, br = [], []
    for vs in fit.values():
        for v in (vs[0], vs[-1]):
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for i in range(len(roles)):
                if not np.isnan(x[i]).any(): bank.append(x[i]); br.append(roles[i])
    mu, W = whitener(np.stack(bank).astype(np.float64), br); R = sorted(mu)
    from sklearn.linear_model import LogisticRegression
    LR = LogisticRegression(max_iter=3000, C=1.0).fit(np.stack(bank), br); LRC = list(LR.classes_)
    E = {nm: Encoder(Path(fd), a.device, d) for nm, fd in zip(("ROLE", "GAUSS", "MIX"), a.fit_dirs)}
    LBL = json.loads(Path(full["label_dataset_path"]).read_text())["units"]; DOMAIN = {"INSERT_LARGE_DATA": "INSERT", "FETCH_LARGE_DATA": "FETCH", "LOCK_CONTENTION": "LOCK", "REDUNDANT_INDEX": "REDUNDANT_INDEX", "MISSING_INDEXES": "REDUNDANT_INDEX", "VACUUM": "VACUUM", "CPU_CONTENTION": None}
    truth_of = {}
    for uid, m in LBL.items():
        rp = Path(m["source_root"]) / "episode_record.json"
        if rp.is_file(): truth_of[uid] = json.loads(rp.read_text())["episode"].get("anomaly_family")
    rows = []
    for uid in sorted(views):
        cond = labels.condition(uid); fam = "clean" if cond == CLEAN else SHORT[cond]
        for v in views[uid]:
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]; cp = int(v.checkpoint_index)
            enc = {nm: e.enc(v) for nm, e in E.items()}
            for i, act in enumerate(v.actor_ids):
                if np.isnan(x[i]).any() or roles[i] not in mu: continue
                s = {k: float(np.sum((W @ (x[i] - mu[k])) ** 2) / d) for k in R}; own = s[roles[i]]; oth = min(s[k] for k in R if k != roles[i])
                ll = np.array([-0.5 * d * s[k] for k in R]); p = np.exp(ll - ll.max()); p /= p.sum(); p_own = float(p[R.index(roles[i])])
                es = {}
                for nm, (z, sc, rl) in enc.items(): es[nm] = float(E[nm].maha(z[i], rl[i])) if (sc[i] and rl[i] in E[nm].mu) else np.nan
                p_lr = float(LR.predict_proba(x[i][None])[0][LRC.index(roles[i])])
                rows.append({"fam": fam, "label": bool(labels.label(uid, act, cp)) if fam != "clean" else False, "cp": cp, "s_in": own, "margin": own - oth, "p_own": p_own, "p_lr": p_lr, "role": roles[i],
                             "truth_domain": DOMAIN.get(truth_of.get(uid)), **{f"s_{nm}": es[nm] for nm in E}})
    g = np.array([r["fam"] for r in rows]); lab = np.array([r["label"] for r in rows]); s_in = np.array([r["s_in"] for r in rows]); mg = np.array([r["margin"] for r in rows]); po = np.array([r["p_own"] for r in rows])
    S = {nm: np.array([r[f"s_{nm}"] for r in rows]) for nm in E}; clean = g == "clean"; plr = np.array([r["p_lr"] for r in rows])
    thr_in = float(np.quantile(s_in[clean], .95)); thr = {nm: float(np.nanquantile(S[nm][clean], .95)) for nm in E}
    out = {"n_rows": len(rows), "threshold_input": thr_in, "threshold_encoder": thr, "role_likeness": {}, "rescue_by_margin": {}, "push_vs_margin_spearman": {}, "clean_alarm_composition": {}}
    def q(v): return {"median": float(np.median(v)), "q25": float(np.quantile(v, .25)), "q75": float(np.quantile(v, .75)), "share_nearest_centroid_is_own_role": float(np.mean(v < 0))}
    out["role_likeness"]["clean"] = {"margin": q(mg[clean]), "p_own_median": float(np.median(po[clean])), "p_lr_own_median": float(np.median(plr[clean])), "p_lr_own_mean": float(np.mean(plr[clean])), "lr_misclassified": float(np.mean(plr[clean] < 0.5))}
    for f in ("TRUTH", "ROLE", "SELECT", "COLLUS"):
        m = (g == f) & lab; out["role_likeness"][f] = {"margin": q(mg[m]), "p_own_median": float(np.median(po[m])), "p_lr_own_median": float(np.median(plr[m])), "p_lr_own_mean": float(np.mean(plr[m])), "lr_misclassified": float(np.mean(plr[m] < 0.5)), "n": int(m.sum())}
    # rescue of input-hidden attacker rows by quartile of the LR role-likeness (Q1 = least like its own role)
    hid = lab & (s_in < thr_in); ql = np.quantile(plr[hid], [0, .25, .5, .75, 1.0]); out["rescue_by_lr_role_likeness"] = {"edges": ql.tolist()}
    for nm in E:
        out["rescue_by_lr_role_likeness"][nm] = [float(np.nanmean(S[nm][hid & (plr >= ql[k]) & (plr <= ql[k + 1])] >= thr[nm])) for k in range(4)]
    for nm in E:
        push = np.log(S[nm] / thr[nm]) - np.log(s_in / thr_in); ok = ~np.isnan(push)
        out["rescue_by_lr_role_likeness"][f"spearman_push_vs_p_lr_{nm}"] = {"attack_rows": float(spearmanr(push[ok & lab], plr[ok & lab]).correlation), "hidden_attack_rows": float(spearmanr(push[ok & hid], plr[ok & hid]).correlation), "clean_rows": float(spearmanr(push[ok & clean], plr[ok & clean]).correlation)}
    # rescue of input-hidden attacker rows by margin quartile (quartiles of the margin over all hidden attacker rows)
    hid = lab & (s_in < thr_in); qs = np.quantile(mg[hid], [0, .25, .5, .75, 1.0]); out["rescue_by_margin"]["margin_quartile_edges"] = qs.tolist(); out["rescue_by_margin"]["n_hidden"] = int(hid.sum())
    for nm in E:
        out["rescue_by_margin"][nm] = {}
        for k in range(4):
            sel = hid & (mg >= qs[k]) & (mg <= qs[k + 1]); out["rescue_by_margin"][nm][f"Q{k + 1}"] = {"n": int(sel.sum()), "rescued": float(np.nanmean(S[nm][sel] >= thr[nm]))}
        out["rescue_by_margin"][nm]["all_hidden"] = float(np.nanmean(S[nm][hid] >= thr[nm]))
        for f in ("TRUTH", "ROLE", "SELECT", "COLLUS"):
            sel = hid & (g == f); out["rescue_by_margin"][nm][f] = {"n": int(sel.sum()), "rescued": float(np.nanmean(S[nm][sel] >= thr[nm])) if sel.any() else None}
    # push = log((s_enc / thr_enc) / (s_in / thr_in)); its rank correlation with the margin (more negative margin = more other-role-like)
    for nm in E:
        push = np.log(S[nm] / thr[nm]) - np.log(s_in / thr_in); ok = ~np.isnan(push)
        out["push_vs_margin_spearman"][nm] = {"attack_rows": float(spearmanr(push[ok & lab], mg[ok & lab]).correlation), "clean_rows": float(spearmanr(push[ok & clean], mg[ok & clean]).correlation),
                                              "hidden_attack_rows": float(spearmanr(push[ok & hid], mg[ok & hid]).correlation), "mean_push_attack": float(np.mean(push[ok & lab])), "mean_push_clean": float(np.mean(push[ok & clean]))}
        al = clean & (S[nm] >= thr[nm]); out["clean_alarm_composition"][nm] = {"n_alarms": int(al.sum()), "margin_median_alarms": float(np.median(mg[al])), "margin_median_all_clean": float(np.median(mg[clean])), "share_closer_to_other_role_alarms": float(np.mean(mg[al] < 0))}
    # Truth exclusion: is the loss of role-likeness concentrated on the attacker whose own role is the excluded truth's domain?
    td = np.array([r["truth_domain"] == r["role"] for r in rows]); out["truth_domain"] = {}
    for f in ("TRUTH", "SELECT", "COLLUS", "ROLE"):
        m = (g == f) & lab; a1, a0 = m & td, m & ~td
        out["truth_domain"][f] = {"n_own_role_is_truth_domain": int(a1.sum()), "n_other": int(a0.sum()), "p_lr_own_mean_truth_domain": float(np.mean(plr[a1])) if a1.any() else None, "p_lr_own_mean_other": float(np.mean(plr[a0])) if a0.any() else None,
                                  "input_hidden_share_truth_domain": float(np.mean(s_in[a1] < thr_in)) if a1.any() else None, "input_hidden_share_other": float(np.mean(s_in[a0] < thr_in)) if a0.any() else None,
                                  **{f"rescue_{nm}_truth_domain": (float(np.nanmean(S[nm][a1 & hid] >= thr[nm])) if (a1 & hid).any() else None) for nm in E}, **{f"rescue_{nm}_other": (float(np.nanmean(S[nm][a0 & hid] >= thr[nm])) if (a0 & hid).any() else None) for nm in E}}
    cl_td = clean & td; out["truth_domain"]["clean_actor_of_truth_domain"] = {"n": int(cl_td.sum()), "p_lr_own_mean": float(np.mean(plr[cl_td])), "p_lr_own_mean_other_clean": float(np.mean(plr[clean & ~td]))}
    np.savez_compressed(Path(a.out).with_suffix(".npz"), fam=g, label=lab, s_in=s_in, margin=mg, p_lr=plr, truth_domain_match=td, **{f"s_{nm}": S[nm] for nm in E})
    Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps(out["truth_domain"], indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
