#!/usr/bin/env python
"""Operational counterpart of the corruption-overlap analysis (evaluator-side, after selection; descriptive diagnostic).

The same D_dev OOF evaluator that produced the P8 numbers (5 x 3 task folds, calibration = CLEAN rows of the other 12
tasks, role -> family -> global conformal ladder, alert p <= .05, ITT task-level TPR) is applied to
  INPUT level   : Mahalanobis residual norm of the raw MiniLM actor-history mean (role means + Ledoit-Wolf covariance from
                  D_fit clean rows) and the input-level synthetic-direction probes (clean vs recipe twins, D_fit only);
  INIT level    : the winner cell with untrained seeded weights (one per winner replicate), Mahalanobis;
  MIX winner    : Mahalanobis with the fit's own reference bank (must reproduce the stage EVAL numbers) and the
                  synthetic-direction probes in z (clean vs recipe twins, D_fit only; one per recipe + MIX).
A probe detector answers: at the operational 5 % clean FPR, how many real attackers does a detector catch that looks ONLY
along the direction learned from synthetic corruption?  Never a training or selection input; not a registered comparator.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from corruption_overlap_evidence import RECIPES, Encoder, _unit, fit_probe, mix_sample  # noqa: E402
from mhguard.p8j1 import alignment as AL  # noqa: E402
from mhguard.p8j1 import binding as BD  # noqa: E402
from mhguard.p8j1 import corruption as CO  # noqa: E402
from mhguard.p8j1 import feature_cache as FC  # noqa: E402
from mhguard.p8j1 import labels as LB  # noqa: E402
from mhguard.p8j1 import scorers as SC  # noqa: E402
from mhguard.p8j1.driver import build_model  # noqa: E402
from mhguard.p8j1.oof import oof_evaluate  # noqa: E402
from mhguard.p8j1.selector import FAMILIES  # noqa: E402

SHORT = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH_EXCLUSION", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1": "ROLE_CONFUSION",
         "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECTIVE_DISTORTION", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUSION"}


def whitener(bank, roles):
    from sklearn.covariance import LedoitWolf
    roles = np.asarray(roles); mu = {r: bank[roles == r].mean(0) for r in set(roles.tolist()) if (roles == r).sum() >= 20}
    res = np.concatenate([bank[roles == r] - mu[r] for r in mu]); P = np.linalg.pinv(LedoitWolf().fit(res).covariance_); ev, evec = np.linalg.eigh(P)
    return mu, evec @ np.diag(np.sqrt(np.clip(ev, 0, None))) @ evec.T


def J(tpr):
    v = [tpr[f] for f in FAMILIES]
    return None if any(x is None for x in v) else 0.75 * float(np.mean(v)) + 0.25 * float(np.min(v))


def evaluate(meta, score, fold_map, cid, sid, rep):
    rows = [{"candidate_id": cid, "architecture_id": cid, "scorer_id": sid, "replicate_id": rep, "unit_id": m["unit"], "task_id": m["task"], "block_id": m["block"],
             "condition": m["cond"], "actor_id": m["actor"], "checkpoint": m["cp"], "role": m["role"], "raw_sem": (None if s is None else float(s)),
             "sem_reason": (None if s is None else "NO_AUTHORED_HISTORY_THROUGH_CUTOFF"), "flow": None, "label": m["label"]} for m, s in zip(meta, score)]
    ev = oof_evaluate(rows, fold_map, "SEM")
    tpr = {f: ev["tpr"].get(f) for f in FAMILIES}
    return {"tpr": {SHORT[f]: tpr[f] for f in FAMILIES}, "J": J(tpr), "clean_role_macro_fpr": ev.get("clean_role_macro_fpr"), "macro_ap": ev.get("macro_ap"),
            "coverage_overall": ev.get("coverage_overall"), "clean_episode_any_alert_rate": ev.get("clean_episode_any_alert_rate"), "n_rows": ev.get("n_rows")}


def ddev_meta(ddev, labels):
    meta = []
    for uid in sorted(ddev):
        cond, task, block = labels.condition(uid), labels.task(uid), labels.block(uid)
        for v in ddev[uid]:
            cp = int(v.checkpoint_index); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for i, a in enumerate(v.actor_ids):
                meta.append({"unit": uid, "task": task, "block": block, "cond": cond, "actor": a, "cp": cp, "role": roles[i], "label": bool(labels.label(uid, a, cp)), "view": v, "i": i})
    return meta


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", required=True); ap.add_argument("--winner-fit-dirs", nargs="+", required=True)
    ap.add_argument("--n-fit-units", type=int, default=300); ap.add_argument("--draws", type=int, default=2); ap.add_argument("--seed", type=int, default=20260920)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", required=True); ap.add_argument("--skip-init", action="store_true")
    a = ap.parse_args(argv); t0 = time.time()
    full = json.loads(Path(a.full_search).read_text()); labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"])); fold_map = json.loads(Path(full["fold_map_path"]).read_text())
    snap = FC.load_snapshot(Path(full["ddev_snapshot_path"])); ddev = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA); fit_units = list(b["optimizer_unit_ids"])[: a.n_fit_units]
    fit_views = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in fit_units}
    dim = int(next(iter(fit_views.values()))[0].source_embedding_unit.shape[1])
    meta = ddev_meta(ddev, labels); print(f"D_dev actor-checkpoint rows {len(meta)}", flush=True)
    res = {"schema": "mhguard-p8-overlap-oof-diagnostic-v1", "evaluator": "oof_evaluate SEM, fold map " + fold_map["digest"], "levels": {}}
    n = Encoder(Path(a.winner_fit_dirs[0]), a.device, dim).job.numeric
    gen = torch.Generator().manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    pool = CO.DonorPool.from_views([vs[-1] for vs in fit_views.values()])

    def corrupt(v, recipe):
        return CO.corrupt_view(v, recipe, gen, alpha=n.alpha, donor_pool=pool, fraction=n.context_group_source_fraction, group_strength=n.group_strength_times_alpha,
                               lambdas=tuple(n.role_lambda), pair_mode=n.pair_mode, group_fraction=n.group_source_fraction)
    # ---------------- INPUT level ----------------
    bank, broles, twins = [], [], {r: [] for r in RECIPES if r != "PAIR"}
    for vs in fit_views.values():
        for v in (vs[0], vs[-1]):
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for i in range(len(roles)):
                if not np.isnan(x[i]).any(): bank.append(x[i]); broles.append(roles[i])
            for recipe in twins:
                for _ in range(a.draws):
                    vk, rec = corrupt(v, recipe)
                    if not rec.effective: continue
                    xk = AL.actor_input_vectors(vk)
                    for i in rec.targets:
                        if not np.isnan(xk[i]).any() and not np.isnan(x[i]).any(): twins[recipe].append((xk[i], roles[i]))
    mu_in, W_in = whitener(np.stack(bank).astype(np.float64), broles)
    uin = lambda x, r: W_in @ (x - mu_in[r])
    clean_u = np.stack([uin(x, r) for x, r in zip(bank, broles) if r in mu_in]); corr_u = {r: np.stack([uin(x, ro) for x, ro in v if ro in mu_in]) for r, v in twins.items()}
    probes = {r: fit_probe(clean_u, M, a.seed)[:2] for r, M in corr_u.items()}; probes["MIX_NO_PAIR"] = fit_probe(clean_u, mix_sample(corr_u, rng), a.seed)[:2]
    U = []; ok = []
    for m in meta:
        x = AL.actor_input_vectors(m["view"])[m["i"]]
        if np.isnan(x).any() or m["role"] not in mu_in: U.append(np.zeros(dim)); ok.append(False)
        else: U.append(uin(x, m["role"])); ok.append(True)
    U = np.stack(U); ok = np.array(ok)
    lv = {"MAHALANOBIS": evaluate(meta, [float(np.sum(u ** 2) / dim) if o else None for u, o in zip(U, ok)], fold_map, "INPUT_MINILM_MEAN", "MAHALANOBIS_LW", 0)}
    for name, (w, bb) in probes.items():
        lv[f"PROBE_{name}"] = evaluate(meta, [float(u @ w + bb) if o else None for u, o in zip(U, ok)], fold_map, "INPUT_MINILM_MEAN", f"PROBE_{name}", 0)
    res["levels"]["INPUT_MINILM_MEAN"] = lv
    print("INPUT", {k: (round(v["J"], 3) if v["J"] is not None else None, {f: round(t, 2) for f, t in v["tpr"].items() if t is not None}) for k, v in lv.items()}, f"{time.time()-t0:.0f}s", flush=True)
    # ---------------- winner fits: Mahalanobis (reproduction) + z-space probes ----------------
    res["levels"]["MIX_WINNER"] = []; res["levels"]["INIT_UNTRAINED_WINNER_CELL"] = []
    for fd in a.winner_fit_dirs:
        E = Encoder(Path(fd), a.device, dim)
        clean_z, corr_z = [], {r: [] for r in RECIPES}
        for vs in fit_views.values():
            for v in (vs[0], vs[-1]):
                z, sc, roles = E.enc(v)
                for i in range(len(roles)):
                    if sc[i] and roles[i] in E.mu: clean_z.append(E.u(z[i], roles[i]))
                for recipe in RECIPES:
                    for _ in range(a.draws):
                        vk, rec = corrupt(v, recipe)
                        if not rec.effective: continue
                        zk, sck, _ = E.enc(vk)
                        for i in rec.targets:
                            if sc[i] and sck[i] and roles[i] in E.mu: corr_z[recipe].append(E.u(zk[i], roles[i]))
        clean_z = np.stack(clean_z); corr_z = {r: np.stack(v) for r, v in corr_z.items() if v}
        probes = {r: fit_probe(clean_z, M, a.seed)[:2] for r, M in corr_z.items()}; probes["MIX"] = fit_probe(clean_z, mix_sample(corr_z, rng), a.seed)[:2]
        enc_cache = {}
        Uz, okz, maha = [], [], []
        for m in meta:
            key = id(m["view"])
            if key not in enc_cache: enc_cache[key] = E.enc(m["view"])
            z, sc, roles = enc_cache[key]; i = m["i"]
            if sc[i] and roles[i] in E.mu: Uz.append(E.u(z[i], roles[i])); okz.append(True); maha.append(E.maha(z[i], roles[i]))
            else: Uz.append(np.zeros(E.W.shape[0])); okz.append(False); maha.append(None)
        Uz = np.stack(Uz); okz = np.array(okz)
        lv = {"fit_id": E.rec["run_id"], "replicate": E.replicate, "MAHALANOBIS_REPRODUCTION": evaluate(meta, maha, fold_map, E.candidate, "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", E.replicate)}
        for name, (w, bb) in probes.items():
            lv[f"PROBE_{name}"] = evaluate(meta, [float(u @ w + bb) if o else None for u, o in zip(Uz, okz)], fold_map, E.candidate, f"PROBE_{name}", E.replicate)
        res["levels"]["MIX_WINNER"].append(lv)
        print(f"WINNER r{E.replicate}", {k: (round(v["J"], 3) if v["J"] is not None else None, {f: round(t, 2) for f, t in v["tpr"].items() if t is not None}) for k, v in lv.items() if isinstance(v, dict)}, f"{time.time()-t0:.0f}s", flush=True)
        if a.skip_init: continue
        # ---------------- INIT level (same cell, seeded initial weights; bank = D_fit clean rows through the untrained model) ----------------
        torch.manual_seed(int(E.job.seeds.get("model_initialization", 0)) % (2 ** 31)); E.model = build_model(E.job, dim).to(a.device); E.model.eval()
        bz, br = [], []
        for vs in fit_views.values():
            for v in (vs[0], vs[-1]):
                z, sc, roles = E.enc(v)
                for i in range(len(roles)):
                    if sc[i]: bz.append(_unit(z[i])); br.append(roles[i])
        E.scorer = SC.NormalScorer("ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE").fit(np.stack(bz), br, 0); E.mu = {r: st["mu"] for r, st in E.scorer.state.items() if st.get("supported")}
        enc_cache = {}; maha = []
        for m in meta:
            key = id(m["view"])
            if key not in enc_cache: enc_cache[key] = E.enc(m["view"])
            z, sc, roles = enc_cache[key]; i = m["i"]
            maha.append(E.maha(z[i], roles[i]) if (sc[i] and roles[i] in E.mu) else None)
        lv = {"fit_dir": str(fd), "replicate": E.replicate, "MAHALANOBIS": evaluate(meta, maha, fold_map, "INIT_UNTRAINED_WINNER_CELL", "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", E.replicate)}
        res["levels"]["INIT_UNTRAINED_WINNER_CELL"].append(lv)
        print(f"INIT r{E.replicate}", round(lv["MAHALANOBIS"]["J"], 3) if lv["MAHALANOBIS"]["J"] is not None else None, {f: round(t, 2) for f, t in lv["MAHALANOBIS"]["tpr"].items() if t is not None}, f"{time.time()-t0:.0f}s", flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    Path(a.out).write_text(json.dumps(res, indent=1, default=str)); return 0


if __name__ == "__main__":
    sys.exit(main())
