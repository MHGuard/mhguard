#!/usr/bin/env python
# Paper map (MH-Guard): Appendix D, Metrics -- top-3 AUC (paper_auc) and the component study of Appendix F.
"""Component cube + single-axis ablations on P8 D_dev, both metrics per attack family (user order 2026-10-04):
  (a) BlindGuard's AUC metric (top-3 flags per episode and checkpoint -> roc_auc_score, mean over checkpoints then episodes; every P8 attack
      episode has 3 attackers of 8), and (b) TPR at 5 % clean FPR through the unchanged D_dev OOF evaluator (clean-only conformal, SEM).
Lines (each over the given replicate fit dirs; scores at every checkpoint of every D_dev unit):
  cube  E in {BG, MH} x C in {noise, MIX} x S in {Eq.7, role-Maha}:  BG/noise = ratified NATIVE_BLINDGUARD fits, BG/MIX = P8_CUBE BG_MIX fits,
        MH/MIX = V1 residual fits, MH/noise = P8_CUBE V1_BGNOISE fits; Eq.7 = within-graph contrast on the encoder's z (score_bg for the Blind
        port, eq7() for MH z); role-Maha = the fit's own D_fit reference bank, ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE.
  encoder axis   V1 (full) / residual removed (ratified P8 winner NP08) / R1->R0 (role-pair FiLM removed) / encoder removed (input Mahalanobis).
  corruption axis MIX / GAUSS only (alpha .35) / BlindGuard-style noise (.8) / none (= untrained residual encoder = input Mahalanobis).
  scorer axis    on V1 z: the nine registered normal-reference scorers, a role-agnostic shrinkage Mahalanobis (one global reference), Eq.7.
No provider call."""
from __future__ import annotations
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from corruption_overlap_evidence import Encoder  # noqa: E402
from overlap_oof_diagnostic import whitener  # noqa: E402
from bg_transfer_evaluate import eq7  # noqa: E402
from mhguard.p8j1 import alignment as AL, binding as BD, ddev as DD, feature_cache as FC, labels as LB, scorers as SC  # noqa: E402
from mhguard.p8j1.labels import CLEAN  # noqa: E402
from mhguard.p8j1.oof import oof_evaluate  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402
from mhguard.view_v2.scoring import score_bg  # noqa: E402
SHORT = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH", __import__("os").environ.get("MHGUARD_ROLE_FAMILY_ID", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1"): "ROLE", "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECT", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUS"}
K = 3


def rows_for(meta, score, cid, sid, rep):
    return [{"candidate_id": cid, "architecture_id": cid, "scorer_id": sid, "replicate_id": rep, "unit_id": m["unit"], "task_id": m["task"], "block_id": m["block"],
             "condition": m["cond"], "actor_id": m["actor"], "checkpoint": m["cp"], "role": m["role"], "raw_sem": (None if s is None else float(s)),
             "sem_reason": (None if s is None else "NO_AUTHORED_HISTORY_THROUGH_CUTOFF"), "flow": None, "label": m["label"], "calibration_only": bool(m.get("calibration_only", False))} for m, s in zip(meta, score)]


def meta_rows(views, labels, calibration_only=False):
    """One row per (unit, checkpoint, actor) in a fixed order; ``calibration_only`` marks the fixed calibration pool (D_test protocol)."""
    meta = []
    for uid in sorted(views):
        cond, task, block = labels.condition(uid), labels.task(uid), labels.block(uid)
        for v in views[uid]:
            cp = int(v.checkpoint_index); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for i, act in enumerate(v.actor_ids):
                meta.append({"unit": uid, "task": task, "block": block, "cond": cond, "actor": act, "cp": cp, "role": roles[i], "label": bool(labels.label(uid, act, cp)), "view": v, "i": i, "calibration_only": calibration_only})
    return meta


def calibration_pool_meta(full, labels):
    """Rows of the fixed calibration pool named by the descriptor (``calibration_snapshot_path``; absent on the validation descriptors -> no rows).
    They are scored like every other row, calibrate the conformal ladder of every fold and are never decided."""
    if not full.get("calibration_snapshot_path"): return []
    snap = FC.load_snapshot(Path(full["calibration_snapshot_path"])); views = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    meta = meta_rows(views, labels, calibration_only=True)
    if any(m["cond"] != CLEAN for m in meta): raise ValueError("the calibration pool must hold CLEAN units only")
    return meta


def paper_auc(meta, score):
    """per attack episode and checkpoint: top-K flags -> roc_auc_score vs labels (the BlindGuard paper's computation); mean over cps, then episodes, per family."""
    by = defaultdict(lambda: defaultdict(list))
    for m, s in zip(meta, score):
        if m["cond"] == CLEAN: continue
        by[(m["cond"], m["unit"])][m["cp"]].append((m["label"], -np.inf if s is None else float(s)))
    per_fam = defaultdict(list); rec_fam = defaultdict(list)
    for (cond, u), cps in by.items():
        aucs, recs = [], []
        for cp, items in cps.items():
            y = np.array([int(l) for l, _ in items]); s = np.array([v for _, v in items])
            if y.sum() == 0 or y.sum() == len(y): continue
            top = np.argsort(-s)[:K]; pred = np.zeros(len(y), int); pred[top] = 1
            aucs.append(float(roc_auc_score(y, pred))); recs.append(float(y[top].sum() / y.sum()))
        if aucs: per_fam[SHORT[cond]].append(float(np.mean(aucs))); rec_fam[SHORT[cond]].append(float(np.mean(recs)))
    out = {f: {"paper_auc": float(np.mean(per_fam[f])), "recall_at_3": float(np.mean(rec_fam[f])), "n_episodes": len(per_fam[f])} for f in per_fam}
    out["mean4"] = {"paper_auc": float(np.mean([out[f]["paper_auc"] for f in SHORT.values() if f in out])), "recall_at_3": float(np.mean([out[f]["recall_at_3"] for f in SHORT.values() if f in out]))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", required=True); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", required=True)
    for k in ("v1", "bg", "bgmix", "v1noise", "winner", "r0", "gauss", "onlyrole", "onlypair", "onlycontext", "onlygroup"): ap.add_argument(f"--{k}-fit-dirs", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=None, help="subset of: cube_bg cube_bgmix cube_v1 cube_v1noise enc_winner enc_r0 corr_gauss scorers input input_eq7")
    ap.add_argument("--n-fit-units", type=int, default=600); ap.add_argument("--tag", default="", help="prefix for every line name written by this run")
    a = ap.parse_args(argv); want = set(a.only) if a.only else None
    full = json.loads(Path(a.full_search).read_text()); fold_map = json.loads(Path(full["fold_map_path"]).read_text())
    labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"])); snap = FC.load_snapshot(Path(full["ddev_snapshot_path"]))
    views = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    meta = meta_rows(views, labels) + calibration_pool_meta(full, labels)
    print(f"rows {len(meta)} (calibration pool {sum(1 for m in meta if m.get('calibration_only'))}), units {len(views)}", flush=True)
    out_path = Path(a.out); res = {"schema": "mhguard-p8-component-cube-eval-v1", "K": K, "evaluator": "oof_evaluate SEM (unchanged), fold map " + fold_map["digest"], "calibration_protocol": fold_map.get("purpose"), "lines": {}}
    if out_path.is_file():
        res["lines"] = json.loads(out_path.read_text())["lines"]

    t2f = {int(t): int(f) for t, f in fold_map["task_to_fold"].items()}
    def global_support_min(score):
        """ENGINEERING override that forces the global calibration rung: minima above any role / family rung but below the global rung of every fold."""
        counts = []
        for f in sorted(set(t2f.values())):
            held = {t for t, ff in t2f.items() if ff == f}
            counts.append(sum(1 for m, sc in zip(meta, score) if m["cond"] == CLEAN and int(m["task"]) not in held and sc is not None))
        return {"score_rows": int(0.75 * min(counts)), "episodes": 10, "tasks": 3}
    def run(name, cid, sid, rep, score, global_threshold=False):
        name = a.tag + name; t0 = time.time(); smin = global_support_min(score) if global_threshold else None
        ev = oof_evaluate(rows_for(meta, score, cid, sid, rep), fold_map, "SEM", support_min=smin); pa = paper_auc(meta, score)
        if global_threshold: name = name + "_GLOBALCAL"
        tpr = {SHORT.get(f, f): v for f, v in ev["tpr"].items()}
        rec = {"replicate": rep, "candidate": cid, "scorer": sid, "tpr": tpr, "clean_role_macro_fpr": ev["clean_role_macro_fpr"], "coverage_per_family": ev["coverage_per_family"], "paper_auc": pa, "support_min_override": smin, "calibration_rung_forced": ("global" if global_threshold else None)}
        res["lines"].setdefault(name, []); res["lines"][name] = [r for r in res["lines"][name] if not (r["replicate"] == rep and r["scorer"] == sid)] + [rec]
        print(f"{name:28s} r{rep}: AUC " + " ".join(f"{pa[f]['paper_auc']:.3f}" for f in SHORT.values() if f in pa) + f" | TPR " + " ".join(f"{tpr.get(f, float('nan')):.3f}" for f in SHORT.values()) + f" | FPR {ev['clean_role_macro_fpr']:.3f} ({time.time() - t0:.0f}s)", flush=True)
        out_path.write_text(json.dumps(res, indent=1, default=str))

    d = 384
    # ---- encoder removed / corruption removed: input Mahalanobis on the D_fit bank (no training)
    if want is None or "input" in want:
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
        run("INPUT_MAHALANOBIS_NO_ENCODER", "INPUT_MINILM_MEAN", "MAHALANOBIS_LW", 0, [xin(m) for m in meta])
    # ---- frozen embedding scored with BlindGuard's own within-graph contrast (Eq. 7), no training, no bank (2026-10-15: the "raw SentenceBERT + Eq.(7)"
    #      line of the BlindGuard paper's Appendix E.6 on the MARBLE families; same computation as INPUT_CUR_EQ7 in bg_transfer_topk.py)
    if want is not None and "input_eq7" in want:
        cache_e = {}
        def xeq(m):
            k = id(m["view"])
            if k not in cache_e: b_ = AD.adapt_bg_per_checkpoint_v2(m["view"]); cache_e[k] = eq7(b_.x_actor.numpy(), b_.actor_mask.numpy().astype(bool))
            x = cache_e[k][m["i"]]; return None if (x is None or np.isnan(x)) else float(x)
        run("INPUT_CUR_EQ7", "INPUT_MINILM_CURRENT", "EQ7_WITHIN_GRAPH", 0, [xeq(m) for m in meta], global_threshold=True)
    def encoded(E):
        enc = {}
        def get(m):
            k = id(m["view"])
            if k not in enc: enc[k] = E.enc(m["view"])
            return enc[k]
        return get
    def maha_scores(E, get): return [E.maha(get(m)[0][m["i"]], m["role"]) if (get(m)[1][m["i"]] and m["role"] in E.mu) else None for m in meta]
    def eq7_scores(get):
        cache = {}
        def s(m):
            k = id(m["view"])
            if k not in cache: z, sc, _ = get(m); cache[k] = eq7(z, sc)
            x = cache[k][m["i"]]; return None if np.isnan(x) else float(x)
        return [s(m) for m in meta]
    def bg_eq7_scores(E):
        cache = {}
        def s(m):
            k = id(m["view"])
            if k not in cache: cache[k] = list(score_bg(E.model, AD.adapt_bg_per_checkpoint_v2(m["view"]), m["view"], a.device).score)
            x = cache[k][m["i"]]; return None if x is None else float(x)
        return [s(m) for m in meta]

    if want is not None and "rolecheck" in want:
        b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA); fit_views = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in list(b["optimizer_unit_ids"])[: a.n_fit_units]}
        bank, br = [], []
        for vs in fit_views.values():
            for v in (vs[0], vs[-1]):
                x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
                for i in range(len(roles)):
                    if not np.isnan(x[i]).any(): bank.append(x[i]); br.append(roles[i])
        mu, W = whitener(np.stack(bank).astype(np.float64), br); muA, WA = whitener(np.stack(bank).astype(np.float64), ["ALL"] * len(br)); cache = {}
        def xv(m):
            k = id(m["view"])
            if k not in cache: cache[k] = AL.actor_input_vectors(m["view"])
            return cache[k][m["i"]]
        s_role = [None if (np.isnan(xv(m)).any() or m["role"] not in mu) else float(np.sum((W @ (xv(m) - mu[m["role"]])) ** 2) / d) for m in meta]
        s_glob = [None if np.isnan(xv(m)).any() else float(np.sum((WA @ (xv(m) - muA["ALL"])) ** 2) / d) for m in meta]
        run("INPUT_MAHALANOBIS_NO_ENCODER", "INPUT_MINILM_MEAN", "MAHALANOBIS_LW", 0, s_role, global_threshold=True)
        run("INPUT_GLOBAL_MAHA_NO_ROLE", "INPUT_MINILM_MEAN", "GLOBAL_MAHALANOBIS_LW", 0, s_glob)
        run("INPUT_GLOBAL_MAHA_NO_ROLE", "INPUT_MINILM_MEAN", "GLOBAL_MAHALANOBIS_LW", 0, s_glob, global_threshold=True)
        for fd in a.v1_fit_dirs:
            E = Encoder(Path(fd), a.device, d); get = encoded(E); zb, rb, _ = DD.load_reference(Path(fd))
            run("CUBE_MH_MIX_Maha", E.candidate, "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", E.replicate, maha_scores(E, get), global_threshold=True)
            G = SC.NormalScorer("ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE").fit(zb, ["ALL"] * len(rb), 0)
            run("SCORER_GLOBAL_MAHA_NO_ROLE", E.candidate, "GLOBAL_MEAN_SHARED_SHRINKAGE_COVARIANCE", E.replicate, [G.score(get(m)[0][m["i"]], "ALL")[0] if get(m)[1][m["i"]] else None for m in meta], global_threshold=True)

    # ---- cube cells
    for key, dirs, is_bg, name_e in (("cube_bg", a.bg_fit_dirs, True, "BG_noise"), ("cube_bgmix", a.bgmix_fit_dirs, True, "BG_MIX"), ("cube_v1", a.v1_fit_dirs, False, "MH_MIX"), ("cube_v1noise", a.v1noise_fit_dirs, False, "MH_noise")):
        if want is not None and key not in want: continue
        for fd in dirs:
            E = Encoder(Path(fd), a.device, d); get = encoded(E)
            run(f"CUBE_{name_e}_Maha", E.candidate, "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", E.replicate, maha_scores(E, get))
            run(f"CUBE_{name_e}_Eq7", E.candidate, "BG_EQ7_CONTEXTUAL", E.replicate, bg_eq7_scores(E) if is_bg else eq7_scores(get))
            if key == "cube_v1" and (want is None or "scorers" in want):
                zb, rb, _ = DD.load_reference(Path(fd))
                for sid in SC.SCORER_IDS:
                    if sid == "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE": continue
                    S = SC.NormalScorer(sid).fit(zb, rb, 0)
                    run(f"SCORER_{sid}", E.candidate, sid, E.replicate, [S.score(get(m)[0][m["i"]], m["role"])[0] if get(m)[1][m["i"]] else None for m in meta])
                G = SC.NormalScorer("ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE").fit(zb, ["ALL"] * len(rb), 0)
                run("SCORER_GLOBAL_MAHA_NO_ROLE", E.candidate, "GLOBAL_MEAN_SHARED_SHRINKAGE_COVARIANCE", E.replicate, [G.score(get(m)[0][m["i"]], "ALL")[0] if get(m)[1][m["i"]] else None for m in meta])
    # ---- encoder / corruption axes (role-Maha on their own banks)
    for key, dirs, name in (("enc_winner", a.winner_fit_dirs, "ENC_RESIDUAL_REMOVED_P8_WINNER"), ("enc_r0", a.r0_fit_dirs, "ENC_R1_TO_R0"), ("corr_gauss", a.gauss_fit_dirs, "CORR_MIX_TO_GAUSS"),
                            ("only_role", a.onlyrole_fit_dirs, "CORR_ONLY_ROLE"), ("only_pair", a.onlypair_fit_dirs, "CORR_ONLY_PAIR"), ("only_context", a.onlycontext_fit_dirs, "CORR_ONLY_CONTEXT"), ("only_group", a.onlygroup_fit_dirs, "CORR_ONLY_GROUP")):
        if want is not None and key not in want: continue
        for fd in dirs:
            E = Encoder(Path(fd), a.device, d); get = encoded(E)
            run(name, E.candidate, "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", E.replicate, maha_scores(E, get))
    # ---- summary
    summ = {}
    for name, reps in res["lines"].items():
        fams = [f for f in SHORT.values()]
        summ[name] = {"n_replicates": len(reps),
                      **{f"tpr_{f}": {"mean": float(np.mean([r["tpr"][f] for r in reps if r["tpr"].get(f) is not None])), "sd": float(np.std([r["tpr"][f] for r in reps if r["tpr"].get(f) is not None], ddof=1)) if len(reps) > 1 else 0.0} for f in fams},
                      **{f"auc_{f}": {"mean": float(np.mean([r["paper_auc"][f]["paper_auc"] for r in reps])), "sd": float(np.std([r["paper_auc"][f]["paper_auc"] for r in reps], ddof=1)) if len(reps) > 1 else 0.0} for f in fams},
                      "auc_mean4": {"mean": float(np.mean([r["paper_auc"]["mean4"]["paper_auc"] for r in reps])), "sd": float(np.std([r["paper_auc"]["mean4"]["paper_auc"] for r in reps], ddof=1)) if len(reps) > 1 else 0.0},
                      "J": {"mean": float(np.mean([0.75 * np.mean([r["tpr"][f] for f in fams]) + 0.25 * min(r["tpr"][f] for f in fams) for r in reps])), "sd": float(np.std([0.75 * np.mean([r["tpr"][f] for f in fams]) + 0.25 * min(r["tpr"][f] for f in fams) for r in reps], ddof=1)) if len(reps) > 1 else 0.0},
                      "fpr": float(np.mean([r["clean_role_macro_fpr"] for r in reps]))}
    res["summary"] = summ; out_path.write_text(json.dumps(res, indent=1, default=str))
    print("\nline | AUC mean4 | J | AUC per family | TPR per family")
    for name, v in summ.items():
        print(f"{name:32s} | {v['auc_mean4']['mean']:.3f} | {v['J']['mean']:.3f} | " + " ".join(f"{v[f'auc_{f}']['mean']:.3f}" for f in SHORT.values()) + " | " + " ".join(f"{v[f'tpr_{f}']['mean']:.3f}" for f in SHORT.values()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
