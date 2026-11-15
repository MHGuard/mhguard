#!/usr/bin/env python
"""Corruption-attack overlap evidence (evaluator-side, AFTER selection; descriptive, never a training or selection input).

Question for the corruption slide: do the synthetic MIX corruptions occupy the region of the detector's representation
that the real attacks occupy, or did the encoder catch the real attacks for unrelated reasons? Two measurements, both in
the detector's own metric - the whitened residual  u = S^(-1/2) (z - mu_role)  from the fit's D_fit clean reference bank
(mu_role, S = Ledoit-Wolf shared covariance; ||u||^2 * (1/d) is the winner's Mahalanobis score):

 (A) synthetic -> real transfer.  A linear probe is trained ONLY on D_fit clean rows versus their synthetic corrupted twins
     (one probe per recipe, one for the MIX mixture).  It then scores the D_dev rows; AUROC = clean-unit rows vs real
     attacker rows per family (pooled and task-mean), plus bystander rows (non-attackers inside attack episodes).
     Controls: random directions (two-sided), the clean normal-variation principal directions (two-sided), the same probe at
     the INPUT level (mean MiniLM unit vector of the actor's authored history; PAIR has no input-level twin), and the
     winner's Mahalanobis score as the direction-free reference.
 (B) displacement-subspace overlap.  d_real = u(attack episode) - u(clean episode of the same block, actor, checkpoint);
     d_syn = u(corrupted twin) - u(clean) on D_fit clean views.  Energy fraction of d_real inside the top-k subspace of
     d_syn per recipe / MIX; controls: the bystander displacements of the same episodes, the clean normal-variation
     subspace, a random k-subspace (expected k/d), and the other real families' subspaces (scale reference).

Runs every given fit directory (winner replicates; the GAUSS-only ablation replicates as the matched contrast) with the
D_dev / D_fit views loaded once.  Labels are used evaluator-side only.  Writes one JSON per fit and aggregated CSVs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from mhguard.p8j1 import alignment as AL  # noqa: E402
from mhguard.p8j1 import binding as BD  # noqa: E402
from mhguard.p8j1 import corruption as CO  # noqa: E402
from mhguard.p8j1 import ddev as DD  # noqa: E402
from mhguard.p8j1 import feature_cache as FC  # noqa: E402
from mhguard.p8j1 import labels as LB  # noqa: E402
from mhguard.p8j1 import orchestrate as OR  # noqa: E402
from mhguard.p8j1 import scorers as SC  # noqa: E402
from mhguard.p8j1.cells import MIX_WEIGHTS  # noqa: E402
from mhguard.p8j1.driver import build_model  # noqa: E402
from mhguard.p8j1.encoders import encode_view  # noqa: E402
from mhguard.p8j1.labels import CLEAN  # noqa: E402
from mhguard.p8j1.selector import FAMILIES  # noqa: E402

RECIPES = ("GAUSS", "ROLE", "PAIR", "CONTEXT", "GROUP")
SHORT = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH_EXCLUSION", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1": "ROLE_CONFUSION",
         "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECTIVE_DISTORTION", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUSION"}
KS = (2, 4, 8, 16, 32, 64)


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return None
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]), kind="mergesort"), kind="mergesort") + 1
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _unit(x):
    x = np.asarray(x, np.float64)
    return x / max(np.linalg.norm(x), 1e-12)


def topk_basis(M: np.ndarray, k: int) -> np.ndarray:
    _, _, vt = np.linalg.svd(np.asarray(M, np.float64), full_matrices=False)
    return vt[:k].T                                                     # [d, k] orthonormal


def energy(D: np.ndarray, U: np.ndarray) -> float:
    D = np.asarray(D, np.float64)
    return float(np.sum((D @ U) ** 2) / max(np.sum(D ** 2), 1e-12))


def fit_probe(neg: np.ndarray, pos: np.ndarray, seed: int = 0):
    """Balanced L2 logistic regression on standardised features (the corrupted twins are separable, so the problem is
    regularised, C = 0.1); returns (w, b) in the RAW feature coordinates and the in-domain training AUROC."""
    from sklearn.linear_model import LogisticRegression
    X = np.concatenate([neg, pos]); y = np.array([0] * len(neg) + [1] * len(pos))
    m, sd = X.mean(0), X.std(0) + 1e-8
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000, random_state=seed).fit((X - m) / sd, y)
    w = clf.coef_[0].astype(np.float64) / sd; b = float(clf.intercept_[0] - np.dot(w, m))
    return w, b, auroc(pos @ w + b, neg @ w + b)


def mean_diff_direction(neg: np.ndarray, pos: np.ndarray):
    """Non-iterative direction: mean(corrupted) - mean(clean) in the whitened space (unit length); no intercept."""
    w = pos.mean(0) - neg.mean(0); w = w / max(np.linalg.norm(w), 1e-12)
    return w, 0.0, auroc(pos @ w, neg @ w)


def unit_rows(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, np.float64); return M / np.clip(np.linalg.norm(M, axis=1, keepdims=True), 1e-12, None)


def mix_sample(per_recipe: Dict[str, np.ndarray], rng: np.random.Generator) -> np.ndarray:
    w = {r: MIX_WEIGHTS[r] for r in per_recipe}; tot = sum(w.values())
    n_total = min(len(per_recipe[r]) / (w[r] / tot) for r in per_recipe)
    parts = []
    for r, M in per_recipe.items():
        n = int(np.floor(n_total * w[r] / tot))
        parts.append(M[rng.choice(len(M), size=n, replace=False)])
    return np.concatenate(parts)


class Encoder:
    def __init__(self, fit_dir: Path, device: str, dim: int):
        rec = json.loads((fit_dir / "RUN_RECORD.json").read_text())
        sc = rec["stage_and_candidate_id"]
        row = {"fit_id": rec["run_id"], "candidate_id": sc["candidate_id"], "architecture_id": sc["candidate_id"], "replicate_id": sc["replicate_id"],
               "numeric_portfolio_id": sc["numeric_portfolio_id"], "stage": sc["stage"], "budget_line": rec["method_and_budget_line"]["budget_line"], "seeds": rec["derived_seed"]}
        self.job = OR._job_from_record(row, rec, device); self.rec = rec; self.device = device; self.fit_dir = fit_dir
        self.model = build_model(self.job, dim).to(device)
        self.model.load_state_dict(torch.load(fit_dir / "best.pt", map_location="cpu", weights_only=True)["model"]); self.model.eval()
        z, roles, _ = DD.load_reference(fit_dir)
        self.scorer = SC.NormalScorer("ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE").fit(z, roles, 0)
        P = self.scorer.shared["precision"]; ev, evec = np.linalg.eigh(P)
        self.W = evec @ np.diag(np.sqrt(np.clip(ev, 0, None))) @ evec.T
        self.mu = {r: st["mu"] for r, st in self.scorer.state.items() if st.get("supported")}
        self.candidate = sc["candidate_id"] + (f"|ABL:{self.job.ablation}" if self.job.ablation else ""); self.replicate = int(sc["replicate_id"])

    @torch.no_grad()
    def enc(self, view):
        return encode_view(self.model, view, family=self.job.baseline_family, relation=self.job.cell.relation, device=self.device)

    def u(self, z, role):
        return self.W @ (_unit(z) - self.mu[role])

    def maha(self, z, role):
        return self.scorer.score(z, role)[0]


def run_fit(E: Encoder, fit_views, ddev_views, labels, *, draws: int, seed: int, keep_rows: bool):
    n = E.job.numeric; t0 = time.time()
    gen = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    pool = CO.DonorPool.from_views([vs[-1] for vs in fit_views.values()])
    # ---- D_fit clean rows + synthetic twins (probe training, synthetic displacement subspaces) ----
    clean_u, clean_x, clean_role = [], [], []
    corr_u = {r: [] for r in RECIPES}; corr_disp = {r: [] for r in RECIPES}; corr_x = {r: [] for r in RECIPES}
    n_noop = {r: 0 for r in RECIPES}
    for uid, vs in fit_views.items():
        for v in (vs[0], vs[-1]):
            z, sc, roles = E.enc(v); x = AL.actor_input_vectors(v)
            for i in range(len(roles)):
                if sc[i] and roles[i] in E.mu and not np.isnan(x[i]).any():
                    clean_u.append(E.u(z[i], roles[i])); clean_x.append(x[i]); clean_role.append(roles[i])
            for recipe in RECIPES:
                for _ in range(draws):
                    vk, rec = CO.corrupt_view(v, recipe, gen, alpha=n.alpha, donor_pool=pool, fraction=n.context_group_source_fraction,
                                              group_strength=n.group_strength_times_alpha, lambdas=tuple(n.role_lambda), pair_mode=n.pair_mode, group_fraction=n.group_source_fraction)
                    if not rec.effective:
                        n_noop[recipe] += 1; continue
                    zk, sck, rolesk = E.enc(vk); xk = AL.actor_input_vectors(vk)
                    for i in rec.targets:
                        if not (sc[i] and sck[i] and roles[i] in E.mu):
                            continue
                        uk, uc = E.u(zk[i], roles[i]), E.u(z[i], roles[i])
                        corr_u[recipe].append(uk); corr_disp[recipe].append(uk - uc)
                        if recipe != "PAIR" and not np.isnan(xk[i]).any() and not np.isnan(x[i]).any():
                            corr_x[recipe].append((xk[i], roles[i]))
    clean_u = np.stack(clean_u); clean_x = np.stack(clean_x); clean_role = np.array(clean_role)
    corr_u = {r: np.stack(v) for r, v in corr_u.items() if v}; corr_disp = {r: np.stack(v) for r, v in corr_disp.items() if v}
    # input-level standardisation from D_fit clean rows (role mean, pooled per-dim sd)
    mu_in = {r: clean_x[clean_role == r].mean(0) for r in set(clean_role.tolist())}
    res_in = np.stack([clean_x[i] - mu_in[clean_role[i]] for i in range(len(clean_x))]); sd_in = res_in.std(0) + 1e-6
    xin = lambda x, r: (x - mu_in[r]) / sd_in
    clean_xin = res_in / sd_in
    corr_xin = {r: np.stack([xin(x, role) for x, role in v]) for r, v in corr_x.items() if v}
    t_fit = time.time() - t0
    # ---- D_dev rows ----
    rows = []
    for uid in sorted(ddev_views):
        cond, task, block = labels.condition(uid), labels.task(uid), labels.block(uid)
        for v in ddev_views[uid]:
            z, sc, roles = E.enc(v); x = AL.actor_input_vectors(v); cp = int(v.checkpoint_index)
            for i, a in enumerate(v.actor_ids):
                if not (sc[i] and roles[i] in E.mu):
                    continue
                rows.append({"unit": uid, "task": task, "block": block, "cond": cond, "actor": a, "cp": cp, "role": roles[i], "label": bool(labels.label(uid, a, cp)),
                             "u": E.u(z[i], roles[i]), "x": (xin(x[i], roles[i]) if not np.isnan(x[i]).any() else None), "maha": E.maha(z[i], roles[i])})
    U = np.stack([r["u"] for r in rows]); tasks = np.array([r["task"] for r in rows]); cond = np.array([r["cond"] for r in rows]); lab = np.array([r["label"] for r in rows])
    is_clean = cond == CLEAN
    has_x = np.array([r["x"] is not None for r in rows]); X = np.stack([r["x"] if r["x"] is not None else np.zeros(clean_x.shape[1]) for r in rows])
    maha = np.array([r["maha"] for r in rows], float)
    # synthetic twins on the D_dev clean views (last checkpoint) for the score-distribution figure (never a training input)
    syn_dev = {r: [] for r in RECIPES}
    pool_dev = CO.DonorPool.from_views([vs[-1] for u, vs in ddev_views.items() if labels.condition(u) == CLEAN])
    for uid, vs in ddev_views.items():
        if labels.condition(uid) != CLEAN:
            continue
        v = vs[-1]; z, sc, roles = E.enc(v)
        for recipe in RECIPES:
            vk, rec = CO.corrupt_view(v, recipe, gen, alpha=n.alpha, donor_pool=pool_dev, fraction=n.context_group_source_fraction,
                                      group_strength=n.group_strength_times_alpha, lambdas=tuple(n.role_lambda), pair_mode=n.pair_mode, group_fraction=n.group_source_fraction)
            if not rec.effective:
                continue
            zk, sck, _ = E.enc(vk)
            for i in rec.targets:
                if sc[i] and sck[i] and roles[i] in E.mu:
                    syn_dev[recipe].append(E.u(zk[i], roles[i]))
    syn_dev = {r: np.stack(v) for r, v in syn_dev.items() if v}
    t_dev = time.time() - t0 - t_fit

    def fam_auroc(score: np.ndarray, mask_ok=None):
        ok = np.ones(len(score), bool) if mask_ok is None else mask_ok
        out = {}
        for f in FAMILIES:
            att = ok & (cond == f) & lab; by = ok & (cond == f) & ~lab; cl = ok & is_clean
            per_task = [auroc(score[att & (tasks == t)], score[cl & (tasks == t)]) for t in sorted(set(tasks[att].tolist()))]
            per_task = [a for a in per_task if a is not None]
            out[f] = {"pooled": auroc(score[att], score[cl]), "task_mean": (float(np.mean(per_task)) if per_task else None), "task_sd": (float(np.std(per_task, ddof=1)) if len(per_task) > 1 else None),
                      "bystander_pooled": auroc(score[by], score[cl]), "n_attacker_rows": int(att.sum()), "n_bystander_rows": int(by.sum()), "n_clean_rows": int(cl.sum())}
        return out

    # ---- (A) synthetic -> real transfer probes ----
    probes = {}; probe_w = {}; probes_md = {}; train_auc = {}
    mixM = mix_sample(corr_u, rng)
    for r, M in list(corr_u.items()) + [("MIX", mixM)]:
        w, b, ta = fit_probe(clean_u, M, seed); probe_w[r] = (w, b); probes[r] = fam_auroc(U @ w + b); train_auc[r] = ta
        w2, b2, ta2 = mean_diff_direction(clean_u, M); probes_md[r] = fam_auroc(U @ w2 + b2); train_auc[f"{r}_MEAN_DIFF"] = ta2
    probes["MAHALANOBIS_REFERENCE"] = fam_auroc(maha)
    # controls: random directions and clean normal-variation PCs (two-sided: max(a, 1-a))
    d = U.shape[1]; rnd = rng.standard_normal((200, d)); rnd /= np.linalg.norm(rnd, axis=1, keepdims=True)
    rand_auc = {f: [] for f in FAMILIES}
    for k in range(200):
        a = fam_auroc(U @ rnd[k])
        for f in FAMILIES:
            rand_auc[f].append(max(a[f]["pooled"], 1 - a[f]["pooled"]))
    probes["RANDOM_DIRECTION_2SIDED"] = {f: {"pooled": float(np.mean(v)), "q975": float(np.quantile(v, 0.975)), "max": float(np.max(v))} for f, v in rand_auc.items()}
    Upc = topk_basis(U[is_clean], 3)
    for j in range(3):
        a = fam_auroc(U @ Upc[:, j]); probes[f"CLEAN_PC{j+1}_2SIDED"] = {f: {"pooled": max(a[f]["pooled"], 1 - a[f]["pooled"])} for f in FAMILIES}
    # input-level probes (same recipe twins at the input level; PAIR has none)
    probes_in = {}
    mixX = mix_sample(corr_xin, rng)
    for r, M in list(corr_xin.items()) + [("MIX_NO_PAIR", mixX)]:
        w, b, ta = fit_probe(clean_xin, M, seed); probes_in[r] = fam_auroc(X @ w + b, has_x); train_auc[f"INPUT_{r}"] = ta
    # ---- (B) displacement subspaces ----
    pairs = AL.matched_pairs(labels, list(ddev_views))
    key = {(r["unit"], r["actor"], r["cp"]): i for i, r in enumerate(rows)}
    d_att = {f: [] for f in FAMILIES}; d_by = {f: [] for f in FAMILIES}
    for block, members in pairs.items():
        cu = members[CLEAN]
        for f, ua in members.items():
            if f == CLEAN:
                continue
            comp = set(labels.units[ua].compromised_actor_ids)
            for (u_, a, cp), i in key.items():
                if u_ != ua:
                    continue
                j = key.get((cu, a, cp))
                if j is None or rows[j]["role"] != rows[i]["role"]:
                    continue
                (d_att if a in comp else d_by)[f].append(U[i] - U[j])
    d_att = {f: np.stack(v) for f, v in d_att.items() if v}; d_by = {f: np.stack(v) for f, v in d_by.items() if v}
    sub = {}
    bases = {}
    mixD = mix_sample(corr_disp, rng)
    for r, M in list(corr_disp.items()) + [("MIX", mixD)]:
        bases[r] = {k: topk_basis(M, k) for k in KS}                       # energy-weighted synthetic subspace
        bases[f"{r}_UNITDIR"] = {k: topk_basis(unit_rows(M), k) for k in KS}   # direction-only (each displacement unit length)
    bases["NORMAL_VARIATION"] = {k: topk_basis(U[is_clean], k) for k in KS}
    for f, M in d_att.items():
        bases[f"REAL_{SHORT[f]}"] = {k: topk_basis(M, k) for k in KS}
    for f, M in d_by.items():
        bases[f"BYSTANDER_{SHORT[f]}"] = {k: topk_basis(M, k) for k in KS}
    for tgt_name, tgt in [(f"ATTACKER_{SHORT[f]}", M) for f, M in d_att.items()] + [(f"BYSTANDER_{SHORT[f]}", M) for f, M in d_by.items()]:
        sub[tgt_name] = {"n": int(len(tgt)), "median_norm": float(np.median(np.linalg.norm(tgt, axis=1)))}
        for src, bk in bases.items():
            sub[tgt_name][src] = {str(k): energy(tgt, bk[k]) for k in KS}
        sub[tgt_name]["RANDOM"] = {str(k): float(np.mean([energy(tgt, np.linalg.qr(rng.standard_normal((d, k)))[0]) for _ in range(10)])) for k in KS}
    syn_norms = {r: float(np.median(np.linalg.norm(M, axis=1))) for r, M in corr_disp.items()}
    # ---- score-distribution rows for the figure (MIX probe direction and Mahalanobis) ----
    w, b = probe_w["MIX"]; dist = {}
    def q(s):
        s = np.asarray(s, float); return {"n": int(s.size), "mean": float(s.mean()), "median": float(np.median(s)), "q10": float(np.quantile(s, .1)), "q90": float(np.quantile(s, .9))}
    dist["CLEAN_ROWS"] = q(U[is_clean] @ w + b)
    for f in FAMILIES:
        dist[f"ATTACKER_{SHORT[f]}"] = q(U[(cond == f) & lab] @ w + b); dist[f"BYSTANDER_{SHORT[f]}"] = q(U[(cond == f) & ~lab] @ w + b)
    for r, M in syn_dev.items():
        dist[f"SYN_{r}_ON_DDEV_CLEAN"] = q(M @ w + b)
    row_scores = None
    if keep_rows:
        row_scores = [{"group": "CLEAN_ROWS" if is_clean[i] else (("ATTACKER_" if lab[i] else "BYSTANDER_") + SHORT[cond[i]]), "task": int(tasks[i]), "role": rows[i]["role"], "cp": int(rows[i]["cp"]),
                       "mix_probe_score": float(U[i] @ w + b), "mahalanobis": float(maha[i])} for i in range(len(rows))]
        row_scores += [{"group": f"SYN_{r}_ON_DDEV_CLEAN", "task": None, "role": None, "cp": None, "mix_probe_score": float(s), "mahalanobis": float(np.sum(m ** 2) / d)} for r, M in syn_dev.items() for s, m in zip(M @ w + b, M)]
    return {"schema": "mhguard-p8-corruption-overlap-evidence-v1", "fit_id": E.rec["run_id"], "candidate_id": E.candidate, "replicate_id": E.replicate, "fit_dir": str(E.fit_dir),
            "weights_best_epoch": (E.rec.get("selected_checkpoint_and_model_artifact_uri") or {}).get("best_epoch"),
            "counts": {"dfit_clean_rows": int(len(clean_u)), "dfit_units": len(fit_views), "corrupted_rows": {r: int(len(M)) for r, M in corr_u.items()}, "corruption_noop": n_noop,
                       "ddev_rows": int(len(rows)), "ddev_clean_rows": int(is_clean.sum()), "matched_blocks": len(pairs), "real_displacements": {SHORT[f]: int(len(M)) for f, M in d_att.items()},
                       "bystander_displacements": {SHORT[f]: int(len(M)) for f, M in d_by.items()}, "syn_on_ddev_clean": {r: int(len(M)) for r, M in syn_dev.items()}},
            "whitened_dim": int(d), "median_displacement_norm": {"synthetic": syn_norms, "real_attacker": {SHORT[f]: sub[f"ATTACKER_{SHORT[f]}"]["median_norm"] for f in d_att},
                                                                  "real_bystander": {SHORT[f]: sub[f"BYSTANDER_{SHORT[f]}"]["median_norm"] for f in d_by}},
            "A_transfer_probe_auroc_z": probes, "A_mean_diff_direction_auroc_z": probes_md, "A_probe_training_auroc_in_domain": train_auc,
            "A_transfer_probe_auroc_input_level": probes_in, "B_subspace_energy": sub, "mix_probe_score_distribution": dist,
            "row_scores": row_scores, "seconds": {"dfit_and_synthetic": t_fit, "ddev": t_dev, "total": time.time() - t0},
            "evidence_grade": "E4_DESCRIPTIVE_SELECTION_SET_LABELS_EVALUATOR_ONLY", "feeds_training_or_selection": False}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", required=True); ap.add_argument("--fit-dirs", nargs="+", required=True)
    ap.add_argument("--n-fit-units", type=int, default=300); ap.add_argument("--draws", type=int, default=2); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20260920); ap.add_argument("--out", required=True); ap.add_argument("--keep-rows-for", default=None, help="fit_id whose row-level scores are written")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    full = json.loads(Path(a.full_search).read_text()); labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"]))
    snap = FC.load_snapshot(Path(full["ddev_snapshot_path"]))
    ddev = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA)
    fit_units = list(b["optimizer_unit_ids"])[: a.n_fit_units]
    fit_views = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in fit_units}
    dim = int(next(iter(fit_views.values()))[0].source_embedding_unit.shape[1])
    print(f"loaded D_dev {len(ddev)} units, D_fit {len(fit_views)} units, dim {dim}", flush=True)
    for fd in a.fit_dirs:
        E = Encoder(Path(fd), a.device, dim)
        keep = (a.keep_rows_for is not None and E.rec["run_id"] == a.keep_rows_for)
        res = run_fit(E, fit_views, ddev, labels, draws=a.draws, seed=a.seed, keep_rows=keep)
        name = E.rec["run_id"].replace("|", "__")
        rows = res.pop("row_scores")
        (out / f"{name}.json").write_text(json.dumps(res, indent=1, default=str))
        if rows:
            import csv
            with open(out / f"{name}.row_scores.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(r) for r in rows]
        A = res["A_transfer_probe_auroc_z"]
        print(f"{E.rec['run_id']}  {res['seconds']['total']:.0f}s  MIX-probe AUROC:", {SHORT[f]: round(A['MIX'][f]['pooled'], 3) for f in FAMILIES},
              " maha:", {SHORT[f]: round(A['MAHALANOBIS_REFERENCE'][f]['pooled'], 3) for f in FAMILIES},
              " E16 MIX:", {SHORT[f]: round(res['B_subspace_energy'][f'ATTACKER_{SHORT[f]}']['MIX']['16'], 3) for f in FAMILIES if f'ATTACKER_{SHORT[f]}' in res['B_subspace_energy']}, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
