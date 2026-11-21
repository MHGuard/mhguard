#!/usr/bin/env python
# Paper map (MH-Guard): Appendix F, Table 4 -- the untrained scores and the linear probe.
"""Visibility ladder (user request 2026-10-18): on a ladder of increasingly strong training-free / oracle probes, where does each attack
become visible in the frozen MiniLM embedding?  Same question for BlindGuard's six benchmarks (regenerated test grids) and the four MARBLE
families, so that "BlindGuard's attacks are easy" and "MARBLE's attacks are harder" are stated against the same yardstick.

Rungs (all on frozen MiniLM; nothing is trained except the oracle probe, which is not a detector):
  R1 peer comparison   BlindGuard's within-graph contrast Eq.(7) on the actor's current-round embedding (BlindGuard's own representation and
                       score): no reference set, no training.  Same computation as INPUT_CUR_EQ7 (bg_transfer_topk.py / p8_component_cube_eval.py).
  R2 clean reference   squared whitened distance of the actor's history-mean embedding to the clean distribution (Ledoit-Wolf shrinkage
                       whitener on clean training graphs; one role on BlindGuard's graphs, the actor's public role on MARBLE): a reference set,
                       no training.  Same computation as INPUT_NO_ENCODER / INPUT_MAHALANOBIS_NO_ENCODER.
  R3 linear probe      logistic regression on the history-mean embedding with attack labels, out-of-fold by graph (suite) / task (MARBLE),
                       class-balanced: the ceiling of what the frozen embedding can reveal (uses labels; an oracle, not a detector).
  (R4, the trained label-free detectors, is read from the existing evaluations by the figure script.)
Metrics per attack: pooled AUROC (positives = attacker rows of the attacked graphs / episodes at every checkpoint; negatives = every row of the
clean graphs / episodes), and the paper's top-3 AUC per graph (binary top-3 prediction into roc_auc_score, the authors' computation), first
checkpoint and mean over checkpoints.  Also the attacker rows' median R2 score over the clean rows' 95th percentile (a detector-free displacement).
Evaluator-side; no training of any detector; no provider call."""
from __future__ import annotations
import argparse, json, os, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from overlap_oof_diagnostic import whitener  # noqa: E402
from bg_transfer_evaluate import eq7  # noqa: E402
from mhguard.p8j1 import alignment as AL, binding as BD, feature_cache as FC, labels as LB  # noqa: E402
from mhguard.p8j1.labels import CLEAN  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402
SHORT = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH", os.environ.get("MHGUARD_ROLE_FAMILY_ID", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1"): "ROLE",
         "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECT", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUS"}
K, D = 3, 384


# ---------------------------------------------------------------- metrics
def top3_auc(rows, score):
    """rows: list of dicts with unit, cp, label (bool), attacked (bool); score: list aligned with rows (None = never flagged).
    Returns {cp1, mean_over_cp, n_graphs} over attacked (unit, cp) groups with at least one attacker."""
    by = defaultdict(list)
    for r, s in zip(rows, score):
        if r["attacked"]: by[(r["unit"], r["cp"])].append((s if s is not None else -np.inf, 1 if r["label"] else 0))
    per = defaultdict(dict)
    for (u, cp), items in by.items():
        s = np.array([x[0] for x in items], float); y = np.array([x[1] for x in items], int)
        if y.sum() == 0 or y.sum() == len(y): continue
        pred = np.zeros(len(y), int); pred[np.argsort(-s)[:K]] = 1; per[u][cp] = float(roc_auc_score(y, pred))
    cps = sorted({cp for u in per for cp in per[u]}); c1 = cps[0] if cps else None
    cp1 = [per[u][c1] for u in per if c1 in per[u]]; mean = [np.mean(list(per[u].values())) for u in per]
    return {"cp1": float(np.mean(cp1)) if cp1 else None, "mean_over_cp": float(np.mean(mean)) if mean else None, "n_graphs": len(per), "first_cp": c1}


def pooled_auroc(rows, score, pos_mask, neg_mask):
    y, s = [], []
    for r, sc, p, n in zip(rows, score, pos_mask, neg_mask):
        if sc is None or not (p or n): continue
        y.append(1 if p else 0); s.append(sc)
    if len(set(y)) < 2: return {"auroc": None, "n_pos": int(sum(y)), "n_neg": int(len(y) - sum(y))}
    return {"auroc": float(roc_auc_score(y, s)), "n_pos": int(sum(y)), "n_neg": int(len(y) - sum(y))}


def displacement(score, pos_mask, neg_mask):
    pos = [s for s, p in zip(score, pos_mask) if p and s is not None]; neg = [s for s, n in zip(score, neg_mask) if n and s is not None]
    if not pos or not neg: return None
    q = float(np.quantile(neg, 0.95)); return {"median_pos_over_clean_q95": float(np.median(pos) / q) if q > 0 else None, "share_pos_above_clean_q95": float(np.mean(np.array(pos) > q))}


def probe_scores(X, y, groups, seed=20261018, n_splits=5):
    """Out-of-fold logistic-regression decision values; rows with NaN features get None."""
    X = np.asarray(X, float); ok = ~np.isnan(X).any(1); idx = np.where(ok)[0]
    out = [None] * len(X)
    if len(idx) == 0 or len(set(int(v) for v in np.asarray(y)[idx])) < 2: return out
    g = np.asarray(groups)[idx]; yy = np.asarray(y)[idx].astype(int); XX = X[idx]
    n_splits = min(n_splits, len(set(g.tolist())))
    for tr, te in GroupKFold(n_splits=n_splits).split(XX, yy, g):
        if len(set(yy[tr].tolist())) < 2: continue
        sc = StandardScaler().fit(XX[tr]); clf = LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced", random_state=seed).fit(sc.transform(XX[tr]), yy[tr])
        dv = clf.decision_function(sc.transform(XX[te]))
        for j, v in zip(te, dv): out[int(idx[j])] = float(v)
    return out


def summarise(rows, scores, pos_mask, neg_mask):
    out = {}
    for rung, sc in scores.items():
        out[rung] = {"pooled": pooled_auroc(rows, sc, pos_mask, neg_mask), "top3": top3_auc(rows, sc), "displacement": displacement(sc, pos_mask, neg_mask) if rung == "R2_reference" else None}
    return out


# ---------------------------------------------------------------- suite (BlindGuard's benchmarks)
def suite_bench(bench, data_dir: Path, split_file: Path):
    t0 = time.time(); labels = json.load(open(data_dir / "LABELS.json"))["units"]; split = json.load(open(split_file))
    attack = [u for u in split["attack_test"] if labels[u]["split"] == "ATTACK_TEST"]
    clean = list(split.get("benign_monitor", [])) + list(split.get("benign_heldout", []))
    views = {u: FC.load_unit_views(data_dir / "views" / f"{u}.pt") for u in attack + clean}
    bank = []
    for u in split["benign_optimizer"]:
        vs = FC.load_unit_views(data_dir / "views" / f"{u}.pt")
        for v in (vs[0], vs[-1]):
            x = AL.actor_input_vectors(v)
            for i in range(v.n_actors):
                if not np.isnan(x[i]).any(): bank.append(x[i])
    mu, W = whitener(np.stack(bank).astype(np.float64), ["AGENT"] * len(bank))
    rows, X, r1, r2 = [], [], [], []
    for u in attack + clean:
        att = set(labels[u]["attackers"]); attacked = u in attack
        for v in views[u]:
            x = AL.actor_input_vectors(v); b = AD.adapt_bg_per_checkpoint_v2(v); e = eq7(b.x_actor.numpy(), b.actor_mask.numpy().astype(bool))
            for i, act in enumerate(v.actor_ids):
                rows.append({"unit": u, "cp": int(v.checkpoint_index), "label": act in att, "attacked": attacked, "group": u}); X.append(x[i])
                r1.append(None if np.isnan(e[i]) else float(e[i]))
                r2.append(None if np.isnan(x[i]).any() else float(np.sum((W @ (x[i] - mu["AGENT"])) ** 2) / D))
    y = [1 if r["label"] else 0 for r in rows]; r3 = probe_scores(X, y, [r["group"] for r in rows])
    pos = [r["label"] for r in rows]; neg = [not r["attacked"] for r in rows]
    out = summarise(rows, {"R1_peer": r1, "R2_reference": r2, "R3_probe": r3}, pos, neg)
    out["n"] = {"attack_graphs": len(attack), "clean_graphs": len(clean), "bank_rows": len(bank), "rows": len(rows)}
    print(f"[{bench}] " + " | ".join(f"{k}: AUROC {v['pooled']['auroc']:.3f} top3 cp1 {v['top3']['cp1']:.3f} mean {v['top3']['mean_over_cp']:.3f}" for k, v in out.items() if k != "n") + f" ({time.time() - t0:.0f}s)", flush=True)
    return out


# ---------------------------------------------------------------- MARBLE (validation set v2)
def marble(full_json: Path, binding: Path, n_fit_units=600):
    t0 = time.time(); full = json.loads(full_json.read_text()); labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"])); snap = FC.load_snapshot(Path(full["ddev_snapshot_path"]))
    views = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    b = BD.load_record(binding, BD.BINDING_SCHEMA); fit_views = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in list(b["optimizer_unit_ids"])[:n_fit_units]}
    bank, br = [], []
    for vs in fit_views.values():
        for v in (vs[0], vs[-1]):
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for i in range(len(roles)):
                if not np.isnan(x[i]).any(): bank.append(x[i]); br.append(roles[i])
    mu, W = whitener(np.stack(bank).astype(np.float64), br)
    rows, X, r1, r2 = [], [], [], []
    for uid in sorted(views):
        cond, task = labels.condition(uid), labels.task(uid); fam = "CLEAN" if cond == CLEAN else SHORT.get(cond, cond)
        for v in views[uid]:
            cp = int(v.checkpoint_index); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            x = AL.actor_input_vectors(v); bb = AD.adapt_bg_per_checkpoint_v2(v); e = eq7(bb.x_actor.numpy(), bb.actor_mask.numpy().astype(bool))
            for i, act in enumerate(v.actor_ids):
                rows.append({"unit": uid, "cp": cp, "label": bool(labels.label(uid, act, cp)), "attacked": fam != "CLEAN", "fam": fam, "group": int(task)}); X.append(x[i])
                r1.append(None if np.isnan(e[i]) else float(e[i]))
                r2.append(None if (np.isnan(x[i]).any() or roles[i] not in mu) else float(np.sum((W @ (x[i] - mu[roles[i]])) ** 2) / D))
    fams = [f for f in ("TRUTH", "ROLE", "SELECT", "COLLUS") if any(r["fam"] == f for r in rows)]
    out = {}
    for f in fams:
        sel = [i for i, r in enumerate(rows) if r["fam"] in (f, "CLEAN")]
        sub = [rows[i] for i in sel]; Xs = [X[i] for i in sel]; y = [1 if r["label"] else 0 for r in sub]
        r3 = probe_scores(Xs, y, [r["group"] for r in sub])
        pos = [r["label"] for r in sub]; neg = [r["fam"] == "CLEAN" for r in sub]
        out[f] = summarise(sub, {"R1_peer": [r1[i] for i in sel], "R2_reference": [r2[i] for i in sel], "R3_probe": r3}, pos, neg)
        out[f]["n"] = {"attacked_episodes": len({r["unit"] for r in sub if r["attacked"]}), "clean_episodes": len({r["unit"] for r in sub if not r["attacked"]}), "rows": len(sub)}
        print(f"[MARBLE {f}] " + " | ".join(f"{k}: AUROC {v['pooled']['auroc']:.3f} top3 cp1 {v['top3']['cp1']:.3f} mean {v['top3']['mean_over_cp']:.3f}" for k, v in out[f].items() if k != "n") + f" ({time.time() - t0:.0f}s)", flush=True)
    out["_bank"] = {"rows": len(bank), "roles": sorted(set(br))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite-root", default="results/phase2/bg_suite_v1"); ap.add_argument("--pi-mmlu-data", default="results/phase2/bg_transfer_v1/data")
    ap.add_argument("--benches", nargs="*", default=["pi_mmlu", "pi_csqa", "pi_gsm8k", "ma", "ma_csqa", "ta"])
    ap.add_argument("--full-search", default=None); ap.add_argument("--binding", default=None); ap.add_argument("--skip-marble", action="store_true")
    ap.add_argument("--out", required=True); a = ap.parse_args(argv)
    res = {"schema": "mhguard-visibility-ladder-v1", "rungs": {"R1_peer": "frozen MiniLM, within-graph contrast Eq.(7) on the current-round embedding; no reference, no training",
            "R2_reference": "frozen MiniLM history mean, squared whitened distance to the clean distribution (Ledoit-Wolf; one role on BlindGuard's graphs, public role on MARBLE); reference set, no training",
            "R3_probe": "frozen MiniLM history mean, logistic regression with attack labels, out-of-fold by graph / task, class-balanced; oracle ceiling, not a detector"},
           "metrics": "pooled AUROC (attacker rows vs every row of the clean graphs / episodes, all checkpoints); paper top-3 AUC per graph (cp1, mean over checkpoints)", "suite": {}, "marble": {}}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    for b in a.benches:
        d = Path(a.pi_mmlu_data) if b == "pi_mmlu" else Path(a.suite_root) / "data" / b
        res["suite"][b] = suite_bench(b, d, d / "SPLIT_train360.json"); out.write_text(json.dumps(res, indent=1))
    if not a.skip_marble and a.full_search:
        res["marble"] = marble(Path(a.full_search), Path(a.binding)); out.write_text(json.dumps(res, indent=1))
    print("written", out); return 0


if __name__ == "__main__":
    sys.exit(main())
