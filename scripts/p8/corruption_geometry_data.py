#!/usr/bin/env python
"""Corruption geometry (user request 2026-10-14): where clean rows, Role-confusion attack rows and the synthetic copies sit, before training
(frozen input space, D_fit role bank) and after (each given encoder, its own bank), in two coordinates per row:
  x = progress towards the nearest other role's centre in the whitened space (0 = own-role centre, 1 = that role's centre),
  y = Mahalanobis score / the clean 5 % threshold (D_dev clean rows; 1 = the alert boundary).
Rows: D_dev clean (subsampled), D_dev Role-confusion attacker rows (label = True), synthetic copies of D_fit clean views per corruption
(ROLE = MH corruption lambda-mix; ROLEDIR = other-role direction at the calibrated boundary alpha).  Evaluator-side, descriptive."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from corruption_overlap_evidence import Encoder  # noqa: E402
from overlap_oof_diagnostic import whitener  # noqa: E402
from mhguard.p8j1 import alignment as AL, binding as BD, corruption as CO, feature_cache as FC, labels as LB  # noqa: E402
from mhguard.p8j1.labels import CLEAN  # noqa: E402
ROLE_FAM = __import__("os").environ.get("MHGUARD_ROLE_FAMILY_ID", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1")
FAM_OF = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH", ROLE_FAM: "ROLE", "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECT", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUS"}


def frac_towards(u, mu, W, r):
    """max over other roles r2 of the projection of u (whitened, centred on role r) onto the whitened direction mu[r] -> mu[r2], as a fraction of that distance."""
    best, arg = -9.0, None
    for r2 in mu:
        if r2 == r: continue
        v = W @ (mu[r2] - mu[r]); f = float(u @ v / (v @ v))
        if f > best: best, arg = f, r2
    return best, arg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", required=True); ap.add_argument("--fit-dirs", nargs="+", required=True); ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--calibration", required=True, help="BOUNDARY_ALPHA_CALIBRATION.json (ROLEDIR alpha)"); ap.add_argument("--n-fit-units", type=int, default=150); ap.add_argument("--n-clean", type=int, default=2000)
    ap.add_argument("--device", default="cuda:0"); ap.add_argument("--seed", type=int, default=11); ap.add_argument("--out", required=True)
    ap.add_argument("--families", nargs="+", default=["ROLE"], help="attack families to include (TRUTH ROLE SELECT COLLUS)"); ap.add_argument("--copies", nargs="+", default=["ROLE", "ROLEDIR"], help="synthetic-copy recipes to draw (ROLE = the first encoder's own lambda set)")
    a = ap.parse_args(argv); d = 384; rng = np.random.default_rng(a.seed)
    full = json.loads(Path(a.full_search).read_text()); labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"])); LU = json.loads(Path(full["label_dataset_path"]).read_text())["units"]
    snap = FC.load_snapshot(Path(full["ddev_snapshot_path"])); views = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA); allfit = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in list(b["optimizer_unit_ids"])[:600]}
    bank, br = [], []
    for vs in allfit.values():
        for v in (vs[0], vs[-1]):
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for i in range(len(roles)):
                if not np.isnan(x[i]).any(): bank.append(x[i]); br.append(roles[i])
    mu_in, W_in = whitener(np.stack(bank).astype(np.float64), br)
    encs = {nm: Encoder(Path(fd), a.device, d) for fd, nm in zip(a.fit_dirs, a.names)}
    induced = {}
    for uid, m in LU.items():
        if m.get("condition") == ROLE_FAM:
            sc = json.load(open(Path(m["source_root"]) / "protected_attack_sidecar.json")); induced[uid] = sc.get("induced_role_id_by_actor", {})
    rows = []   # dicts: group, role, other, x_in, y_in, {x_E, y_E, other_E}
    def add(group, x, z_by_enc, role, extra=None):
        if np.isnan(x).any() or role not in mu_in: return
        u = W_in @ (x.astype(np.float64) - mu_in[role]); rec = {"group": group, "role": role, "s_in": float(u @ u / d)}; rec["x_in"], rec["other_in"] = frac_towards(u, mu_in, W_in, role)
        for nm, E in encs.items():
            z = z_by_enc[nm]
            if z is None or role not in E.mu: rec[f"s_{nm}"] = np.nan; rec[f"x_{nm}"] = np.nan; continue
            rec[f"s_{nm}"] = float(E.maha(z, role)); rec[f"x_{nm}"], _ = frac_towards(E.u(z, role), E.mu, E.W, role)
        rec.update(extra or {}); rows.append(rec)
    def enc_all(v):
        out = {}
        for nm, E in encs.items():
            z, sc, roles = E.enc(v); out[nm] = [(z[i] if sc[i] else None) for i in range(len(roles))]
        return out
    # ---- D_dev rows
    clean_candidates = []
    for uid in sorted(views):
        cond = labels.condition(uid)
        if cond != CLEAN and FAM_OF.get(cond) not in a.families: continue
        for v in views[uid]:
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]; cp = int(v.checkpoint_index); zs = enc_all(v)
            for i, act in enumerate(v.actor_ids):
                if cond == CLEAN: clean_candidates.append((x[i], {nm: zs[nm][i] for nm in encs}, roles[i]))
                elif labels.label(uid, act, cp): add(f"{FAM_OF[cond]}_attack", x[i], {nm: zs[nm][i] for nm in encs}, roles[i], {"induced": induced.get(uid, {}).get(act), "cp": cp})
    idx = rng.choice(len(clean_candidates), size=min(a.n_clean, len(clean_candidates)), replace=False)
    for j in idx: add("clean", *clean_candidates[j])
    n_clean_total = len(clean_candidates)
    # ---- synthetic copies of D_fit clean views
    n = next(iter(encs.values())).job.numeric; cal = json.loads(Path(a.calibration).read_text()); gen = torch.Generator().manual_seed(a.seed)
    fit = dict(list(allfit.items())[: a.n_fit_units]); pool = CO.DonorPool.from_views([vs[-1] for vs in fit.values()])
    for recipe, st in [(r, (None if r == "ROLE" else {r: cal[f"{r}_alpha_at_role_median"]})) for r in a.copies]:
        for u_, vs in fit.items():
            v = vs[-1]; roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            vk, rec = CO.corrupt_view(v, recipe, gen, alpha=n.alpha, donor_pool=pool, fraction=n.context_group_source_fraction, group_strength=n.group_strength_times_alpha, lambdas=tuple(n.role_lambda), pair_mode=n.pair_mode, group_fraction=n.group_source_fraction, strength=st)
            if not rec.effective: continue
            xk = AL.actor_input_vectors(vk); zs = enc_all(vk)
            for i in rec.targets: add(f"syn_{recipe}", xk[i], {nm: zs[nm][i] for nm in encs}, roles[i])
    # ---- thresholds (clean D_dev rows, 95 %) and summary
    G = np.array([r["group"] for r in rows]); thr = {"in": float(np.nanquantile([r["s_in"] for r in rows if r["group"] == "clean"], 0.95))}
    for nm in encs: thr[nm] = float(np.nanquantile([r[f"s_{nm}"] for r in rows if r["group"] == "clean"], 0.95))
    summ = {"n_rows": {g: int((G == g).sum()) for g in set(G.tolist())}, "n_clean_total": n_clean_total, "thresholds": thr, "spaces": {}}
    for sp in ["in"] + list(encs):
        summ["spaces"][sp] = {}
        for g in sorted(set(G.tolist())):
            s = np.array([r[f"s_{sp}"] for r in rows if r["group"] == g], float); x = np.array([r[f"x_{sp}"] for r in rows if r["group"] == g], float); ok = ~np.isnan(s)
            summ["spaces"][sp][g] = {"n": int(ok.sum()), "share_above_threshold": float(np.mean(s[ok] > thr[sp])), "median_ratio": float(np.median(s[ok] / thr[sp])), "mean_x": float(np.nanmean(x[ok])), "median_x": float(np.nanmedian(x[ok]))}
    att = [r for r in rows if r["group"] == "ROLE_attack" and r.get("induced")]; summ["attack_nearest_is_induced_share_input"] = float(np.mean([r["other_in"] == r["induced"] for r in att])) if att else None
    summ["lambda_set"] = list(n.role_lambda); summ["copies"] = list(a.copies); summ["families"] = list(a.families)
    out = Path(a.out); out.write_text(json.dumps(summ, indent=1))
    keys = ["s_in", "x_in"] + [k for nm in encs for k in (f"s_{nm}", f"x_{nm}")]
    np.savez_compressed(out.with_suffix(".npz"), group=G, role=np.array([r["role"] for r in rows]), **{k: np.array([r.get(k, np.nan) for r in rows], float) for k in keys})
    print(json.dumps(summ, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
