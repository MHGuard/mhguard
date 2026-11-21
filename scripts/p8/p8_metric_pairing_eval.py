#!/usr/bin/env python
# Paper map (MH-Guard): Section 5.2-5.3, Table 1 -- evaluation under the fixed-count and the clean-calibrated alert.
"""Metric pairing on P8 D_dev (user order 2026-10-08): every cube row (+ G-Safeguard reference, + input Mahalanobis) under
  KNOWN attacker count (k = 3 per episode): BlindGuard's paper AUC (binary top-3 flags -> roc_auc_score) and recall@3 (= the TPR of the
                                            top-3 rule; its FPR is fixed at 0 / 0.2 / 0.4 / 0.6 by construction);
  UNKNOWN attacker count (clean-only conformal threshold, no k): pooled AUROC of the OOF p-value score (attacker rows of the family vs
                                            every clean-episode row; abstention = lowest score) and TPR at 5 % and at 1 % clean FPR
                                            (unchanged oof_evaluate, alert .05 / .01), plus the within-episode continuous AUROC (no k).
Scores come from the same functions as scripts/p8/p8_component_cube_eval.py (imported, unchanged); nothing is retrained; no provider call.
Writes a new file (never overwrites EVAL_P8_COMPONENT_CUBE.json)."""
from __future__ import annotations
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from p8_component_cube_eval import rows_for, paper_auc, SHORT, meta_rows, calibration_pool_meta  # noqa: E402
from corruption_overlap_evidence import Encoder  # noqa: E402
from overlap_oof_diagnostic import whitener  # noqa: E402
from bg_transfer_evaluate import eq7  # noqa: E402
from mhguard.p8j1 import alignment as AL, binding as BD, comparators as CP, feature_cache as FC, labels as LB  # noqa: E402
from mhguard.p8j1.labels import CLEAN  # noqa: E402
from mhguard.p8j1.oof import oof_evaluate, SemanticCalibration  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402
from mhguard.view_v2.scoring import score_bg, score_gs  # noqa: E402
ALERTS = (0.05, 0.01)


def oof_pvalues(rows, fold_map):
    """OOF semantic p-value per row with the unchanged ladder (role -> family -> global), same folds as oof_evaluate; None = abstention.
    Rows flagged ``calibration_only`` (fixed pool, D_test protocol) calibrate every fold and get p = None."""
    t2f = {int(t): int(f) for t, f in fold_map["task_to_fold"].items()}; p = [None] * len(rows)
    cal_only = [r for r in rows if r.get("calibration_only")]
    if any(int(r["task_id"]) in t2f or r["condition"] != CLEAN for r in cal_only): raise ValueError("calibration-only rows must be CLEAN rows of non-evaluated tasks")
    for f in sorted(set(t2f.values())):
        held = {t for t, ff in t2f.items() if ff == f}
        calib = SemanticCalibration([r for r in rows if not r.get("calibration_only") and r["condition"] == CLEAN and int(r["task_id"]) not in held] + cal_only, None)
        for i, r in enumerate(rows):
            if not r.get("calibration_only") and int(r["task_id"]) in held: p[i] = calib.p(r)["p"]
    return p


def unknown_block(rows, pvals):
    keep = [not r.get("calibration_only") for r in rows]; rows = [r for r, k in zip(rows, keep) if k]; pvals = [v for v, k in zip(pvals, keep) if k]   # calibration-pool rows are never scored
    score = np.array([0.0 if v is None else 1.0 - float(v) for v in pvals]); cond = np.array([r["condition"] for r in rows]); lab = np.array([bool(r["label"]) for r in rows])
    neg = cond == CLEAN; out = {"pooled_auroc": {}, "per_episode_auroc": {}}
    for fam_long, fam in SHORT.items():
        pos = (cond == fam_long) & lab
        if pos.sum() and neg.sum(): out["pooled_auroc"][fam] = float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[score[pos], score[neg]]))
        by = defaultdict(list)
        for i, r in enumerate(rows):
            if r["condition"] == fam_long: by[(r["unit_id"], int(r["checkpoint"]))].append((lab[i], score[i]))
        ep = defaultdict(list)
        for (u, cp), items in by.items():
            y = np.array([a for a, _ in items]); s = np.array([b for _, b in items])
            if y.sum() and (~y).sum(): ep[u].append(float(roc_auc_score(y.astype(int), s)))
        if ep: out["per_episode_auroc"][fam] = float(np.mean([np.mean(v) for v in ep.values()]))
    for k in ("pooled_auroc", "per_episode_auroc"):
        v = out[k]; out[k]["mean4"] = float(np.mean([v[f] for f in SHORT.values() if f in v])) if len(v) == 4 else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", required=True); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", required=True)
    for k in ("v1", "bg", "bgmix", "v1noise", "gs"): ap.add_argument(f"--{k}-fit-dirs", nargs="*", default=[])
    ap.add_argument("--n-fit-units", type=int, default=600); ap.add_argument("--extra", nargs="+", action="append", default=[], help="NAME DIR [DIR ...]: extra MH fit lines scored with their own role bank")
    ap.add_argument("--skip-base", action="store_true", help="skip the cube / input / G-Safeguard lines (only --extra)")
    ap.add_argument("--extra-eq7", nargs="+", action="append", default=[], help="NAME DIR [DIR ...]: extra MH fit lines scored with the within-graph Eq.7 contrast on their z")
    ap.add_argument("--tag", default="", help="prefix for every line name written by this run"); a = ap.parse_args(argv)
    full = json.loads(Path(a.full_search).read_text()); fold_map = json.loads(Path(full["fold_map_path"]).read_text())
    labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"])); snap = FC.load_snapshot(Path(full["ddev_snapshot_path"]))
    views = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}; views_by_id = {v.view_id: (u, v) for u in views for v in views[u]}
    meta = meta_rows(views, labels) + calibration_pool_meta(full, labels)
    print(f"rows {len(meta)} (calibration pool {sum(1 for m in meta if m.get('calibration_only'))}), units {len(views)}", flush=True)
    out_path = Path(a.out); res = {"schema": "mhguard-p8-metric-pairing-eval-v1", "alerts": list(ALERTS), "lines": {}, "calibration_protocol": fold_map.get("purpose")}
    if out_path.is_file(): res["lines"] = json.loads(out_path.read_text())["lines"]

    def run(name, cid, sid, rep, score):
        name = a.tag + name; t0 = time.time(); rows = rows_for(meta, score, cid, sid, rep); known = paper_auc(meta, score)
        tpr, fpr = {}, {}
        for al in ALERTS:
            ev = oof_evaluate(rows, fold_map, "SEM", alert=al); tpr[str(al)] = {SHORT.get(f, f): v for f, v in ev["tpr"].items()}; fpr[str(al)] = ev["clean_role_macro_fpr"]
        unk = unknown_block(rows, oof_pvalues(rows, fold_map))
        rec = {"replicate": rep, "candidate": cid, "scorer": sid, "known_count": known, "unknown_count": {**unk, "tpr": tpr, "clean_role_macro_fpr": fpr}}
        res["lines"].setdefault(name, []); res["lines"][name] = [r for r in res["lines"][name] if not (r["replicate"] == rep and r["scorer"] == sid)] + [rec]
        fams = list(SHORT.values())
        print(f"{name:22s} r{rep}: AUC " + " ".join(f"{known[f]['paper_auc']:.3f}" for f in fams if f in known) + " | rec@3 " + " ".join(f"{known[f]['recall_at_3']:.3f}" for f in fams if f in known)
              + " | pAUROC " + " ".join(f"{unk['pooled_auroc'].get(f, float('nan')):.3f}" for f in fams) + " | TPR05 " + " ".join(f"{tpr['0.05'].get(f, float('nan')):.3f}" for f in fams)
              + " | TPR01 " + " ".join(f"{(tpr['0.01'].get(f) if tpr['0.01'].get(f) is not None else float('nan')):.3f}" for f in fams)
              + f" | FPR {(fpr['0.05'] if fpr['0.05'] is not None else float('nan')):.3f}/{(fpr['0.01'] if fpr['0.01'] is not None else float('nan')):.3f} ({time.time() - t0:.0f}s)", flush=True)   # None-safe (2026-11-14 test pass defect)
        out_path.write_text(json.dumps(res, indent=1, default=str))

    d = 384
    def encoded(E):
        enc = {}
        def get(m):
            k = id(m["view"])
            if k not in enc: enc[k] = E.enc(m["view"])
            return enc[k]
        return get
    def maha_scores(E, get): return [E.maha(get(m)[0][m["i"]], m["role"]) if (get(m)[1][m["i"]] and m["role"] in E.mu) else None for m in meta]
    for ex in a.extra:
        name, dirs = ex[0], ex[1:]
        for fd in dirs:
            E = Encoder(Path(fd), a.device, d); get = encoded(E); run(name, E.candidate, "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", E.replicate, maha_scores(E, get))
    def eq7_scores_of(get):
        c = {}
        def s(m):
            k = id(m["view"])
            if k not in c: z, sc, _ = get(m); c[k] = eq7(z, sc)
            v = c[k][m["i"]]; return None if np.isnan(v) else float(v)
        return [s(m) for m in meta]
    for ex in a.extra_eq7:
        name, dirs = ex[0], ex[1:]
        for fd in dirs:
            E = Encoder(Path(fd), a.device, d); get = encoded(E); run(name, E.candidate, "BG_EQ7_CONTEXTUAL", E.replicate, eq7_scores_of(get))
    if a.skip_base:
        a.v1_fit_dirs = a.bg_fit_dirs = a.bgmix_fit_dirs = a.v1noise_fit_dirs = a.gs_fit_dirs = []
    # ---- input Mahalanobis (no encoder)
    b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA); fit_views = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in list(b["optimizer_unit_ids"])[: a.n_fit_units]}
    bank, br = [], []
    for vs in fit_views.values():
        for v in (vs[0], vs[-1]):
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for i in range(len(roles)):
                if not np.isnan(x[i]).any(): bank.append(x[i]); br.append(roles[i])
    mu, W = whitener(np.stack(bank).astype(np.float64), br); cache = {}
    def xin(m):
        k = id(m["view"])
        if k not in cache: cache[k] = AL.actor_input_vectors(m["view"])
        x = cache[k][m["i"]]; return None if (np.isnan(x).any() or m["role"] not in mu) else float(np.sum((W @ (x - mu[m["role"]])) ** 2) / d)
    if not a.skip_base: run("INPUT_MAHALANOBIS_NO_ENCODER", "INPUT_MINILM_MEAN", "MAHALANOBIS_LW", 0, [xin(m) for m in meta])
    # ---- cube cells
    def eq7_scores(get):
        c = {}
        def s(m):
            k = id(m["view"])
            if k not in c: z, sc, _ = get(m); c[k] = eq7(z, sc)
            x = c[k][m["i"]]; return None if np.isnan(x) else float(x)
        return [s(m) for m in meta]
    def bg_eq7_scores(E):
        c = {}
        def s(m):
            k = id(m["view"])
            if k not in c: c[k] = list(score_bg(E.model, AD.adapt_bg_per_checkpoint_v2(m["view"]), m["view"], a.device).score)
            x = c[k][m["i"]]; return None if x is None else float(x)
        return [s(m) for m in meta]
    for dirs, is_bg, name_e in ((a.bg_fit_dirs, True, "BG_noise"), (a.bgmix_fit_dirs, True, "BG_MIX"), (a.v1_fit_dirs, False, "MH_MIX"), (a.v1noise_fit_dirs, False, "MH_noise")):
        for fd in dirs:
            E = Encoder(Path(fd), a.device, d); get = encoded(E)
            run(f"CUBE_{name_e}_Maha", E.candidate, "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", E.replicate, maha_scores(E, get))
            run(f"CUBE_{name_e}_Eq7", E.candidate, "BG_EQ7_CONTEXTUAL", E.replicate, bg_eq7_scores(E) if is_bg else eq7_scores(get))
    # ---- G-Safeguard (supervised reference), same per-row scoring as p8_per_episode_auroc_comparators.py
    for fd in a.gs_fit_dirs:
        fd = Path(fd); rec = json.loads((fd / "RUN_RECORD.json").read_text()); rc = rec["realized_config"]; rep = int(rc["replicate_id"])
        from mhguard.view_v2.models_v2 import GSafeguardPaperPort
        g = GSafeguardPaperPort(dim=d, hidden=int(rc["hidden"]), heads=int(rc["heads"]), layers=int(rc["layers"]), dropout=float(rc["dropout"])).to(a.device)
        g.load_state_dict(torch.load(fd / "best.pt", map_location="cpu", weights_only=True)["model"]); g.eval()
        if a.full_search and full.get("calibration_snapshot_path") and "_pool_views" not in dir():
            _ps = FC.load_snapshot(Path(full["calibration_snapshot_path"])); _pool_views = {u: FC.load_unit_views(Path(_ps["cache_dir"]) / f"{u}.pt") for u in _ps["units"]}
        _gs_views = {**views, **(_pool_views if full.get("calibration_snapshot_path") else {})}   # 2026-11-14: score the fixed calibration pool too (D_test protocol)
        recs = [score_gs(g, v, a.device) for u in sorted(_gs_views) for v in _gs_views[u]]
        _gs_views_by_id = {v.view_id: (u, v) for u in _gs_views for v in _gs_views[u]}
        rows = CP.rows_from_score_records(recs, _gs_views_by_id, labels, method_id="NATIVE_G_SAFEGUARD", replicate_id=rep, numeric_id="C01", scorer_id="GS_SIGMOID")["GS_SIGMOID"]
        lut = {(r["unit_id"], r["actor_id"], int(r["checkpoint"])): r["raw_sem"] for r in rows}
        run("REF_G_SAFEGUARD", "NATIVE_G_SAFEGUARD", "GS_SIGMOID", rep, [lut.get((m["unit"], m["actor"], m["cp"])) for m in meta])
    # ---- summary (mean / sd over replicates)
    fams = list(SHORT.values()); summ = {}
    def ms(vals): vals = [v for v in vals if v is not None]; return {"mean": float(np.mean(vals)), "sd": (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0), "n": len(vals)} if vals else None
    for name, reps in res["lines"].items():
        s = {"n_replicates": len(reps)}
        for f in fams:
            s[f"paper_auc_{f}"] = ms([r["known_count"].get(f, {}).get("paper_auc") for r in reps]); s[f"recall3_{f}"] = ms([r["known_count"].get(f, {}).get("recall_at_3") for r in reps])
            s[f"pooled_auroc_{f}"] = ms([r["unknown_count"]["pooled_auroc"].get(f) for r in reps]); s[f"episode_auroc_{f}"] = ms([r["unknown_count"]["per_episode_auroc"].get(f) for r in reps])
            for al in ALERTS: s[f"tpr{int(al * 100):02d}_{f}"] = ms([r["unknown_count"]["tpr"][str(al)].get(f) for r in reps])
        s["paper_auc_mean4"] = ms([r["known_count"]["mean4"]["paper_auc"] for r in reps]); s["recall3_mean4"] = ms([r["known_count"]["mean4"]["recall_at_3"] for r in reps])
        s["pooled_auroc_mean4"] = ms([r["unknown_count"]["pooled_auroc"].get("mean4") for r in reps]); s["episode_auroc_mean4"] = ms([r["unknown_count"]["per_episode_auroc"].get("mean4") for r in reps])
        for al in ALERTS:
            J = [0.75 * np.mean([r["unknown_count"]["tpr"][str(al)][f] for f in fams]) + 0.25 * min(r["unknown_count"]["tpr"][str(al)][f] for f in fams) for r in reps if all(r["unknown_count"]["tpr"][str(al)].get(f) is not None for f in fams)]
            s[f"J{int(al * 100):02d}"] = ms(J); s[f"fpr{int(al * 100):02d}"] = ms([r["unknown_count"]["clean_role_macro_fpr"][str(al)] for r in reps])
        summ[name] = s
    res["summary"] = summ; out_path.write_text(json.dumps(res, indent=1, default=str)); print("DONE", flush=True); return 0


if __name__ == "__main__":
    sys.exit(main())
