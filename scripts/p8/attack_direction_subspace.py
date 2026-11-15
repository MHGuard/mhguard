#!/usr/bin/env python
"""Attack-direction subspace vs corruption directions (user approval 2026-10-09; evaluator-side, selection set D_dev, no training, no provider call).
(1) Real attack displacements in the INPUT space: delta = x(attacker row) - x(same block / actor / checkpoint in the clean twin), per family;
    PCA per family and pooled -> top-k principal directions (the 'attack subspace'; k chosen so that 80 % of the pooled displacement variance
    is explained, capped at --k-max).  Saved as a basis for a possible attack-informed recipe (ATTDIR), clearly labelled D_dev-estimated.
(2) For every corruption family at its calibrated boundary alpha, synthetic displacements on D_fit clean views; reported: the share of
    displacement energy inside the attack subspace (raw and whitened), against the random-direction baseline k / d, and the same share for
    the real displacements of each family (self-consistency)."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from overlap_oof_diagnostic import whitener  # noqa: E402
from mhguard.p8j1 import alignment as AL, binding as BD, corruption as CO, feature_cache as FC, labels as LB  # noqa: E402
from mhguard.p8j1.labels import CLEAN  # noqa: E402
SHORT = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH", __import__("os").environ.get("MHGUARD_ROLE_FAMILY_ID", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1"): "ROLE", "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECT", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUS"}


def pca(D: np.ndarray, k: int):
    Dc = D - D.mean(0); U, S, Vt = np.linalg.svd(Dc, full_matrices=False); ev = S ** 2 / (S ** 2).sum()
    return Vt[:k], ev[:k], D.mean(0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", required=True); ap.add_argument("--v1-template", required=True)
    ap.add_argument("--calibration", nargs="+", required=True, help="calibration JSONs (alpha_at_role_median per recipe)"); ap.add_argument("--out", required=True)
    ap.add_argument("--k-max", type=int, default=32); ap.add_argument("--n-fit-units", type=int, default=150); ap.add_argument("--draws", type=int, default=2); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv); t0 = time.time(); d = 384
    full = json.loads(Path(a.full_search).read_text()); labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"])); snap = FC.load_snapshot(Path(full["ddev_snapshot_path"]))
    ddev = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA); units = list(b["optimizer_unit_ids"]); fit = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in units[:600]}
    bank, br = [], []
    for vs in fit.values():
        for v in (vs[0], vs[-1]):
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for i in range(len(roles)):
                if not np.isnan(x[i]).any(): bank.append(x[i]); br.append(roles[i])
    mu, W = whitener(np.stack(bank).astype(np.float64), br)
    # (1) real displacements, raw input space
    clean_x = {}
    for uid in sorted(ddev):
        if labels.condition(uid) != CLEAN: continue
        for v in ddev[uid]:
            x = AL.actor_input_vectors(v); cp = int(v.checkpoint_index)
            for i, act in enumerate(v.actor_ids):
                if not np.isnan(x[i]).any(): clean_x[(labels.block(uid), act, cp)] = (x[i], v.role_vocabulary[int(v.actor_public_role_index[i])])
    real = {f: [] for f in SHORT.values()}; real_w = {f: [] for f in SHORT.values()}
    for uid in sorted(ddev):
        cond = labels.condition(uid)
        if cond == CLEAN: continue
        f = SHORT[cond]
        for v in ddev[uid]:
            x = AL.actor_input_vectors(v); cp = int(v.checkpoint_index)
            for i, act in enumerate(v.actor_ids):
                k = (labels.block(uid), act, cp)
                if np.isnan(x[i]).any() or not labels.label(uid, act, cp) or k not in clean_x: continue
                xc, role = clean_x[k]; dl = x[i] - xc; real[f].append(dl)
                if role in mu: real_w[f].append(W @ dl)
    real = {f: np.stack(v) for f, v in real.items()}; real_w = {f: np.stack(v) for f, v in real_w.items()}
    pooled = np.concatenate(list(real.values())); pooled_w = np.concatenate(list(real_w.values()))
    Vt_all, ev_all, _ = pca(pooled, a.k_max); k80 = int(np.searchsorted(np.cumsum(ev_all), 0.8) + 1); k = min(max(k80, 4), a.k_max)
    basis_raw = Vt_all[:k]; Vt_w, ev_w, _ = pca(pooled_w, a.k_max); basis_w = Vt_w[:k]
    fam_basis = {f: pca(real[f], k)[0] for f in real}
    def energy(D, B): return float(np.mean(np.sum((D @ B.T) ** 2, axis=1) / np.maximum(np.sum(D ** 2, axis=1), 1e-12)))
    out = {"k": k, "k80_pooled_raw": k80, "explained_pooled_raw_topk": float(np.cumsum(ev_all)[k - 1]), "explained_pooled_whitened_topk": float(np.cumsum(ev_w)[k - 1]), "random_baseline_k_over_d": k / d,
           "n_real": {f: int(len(v)) for f, v in real.items()}, "real_energy_in_pooled_subspace_raw": {f: energy(real[f], basis_raw) for f in real}, "real_energy_in_pooled_subspace_whitened": {f: energy(real_w[f], basis_w) for f in real_w},
           "family_subspace_overlap_raw": {f: {g: float(np.mean(np.sum((fam_basis[f] @ fam_basis[g].T) ** 2, axis=1))) for g in fam_basis} for f in fam_basis}, "synthetic": {}}
    # (2) synthetic displacements at the calibrated boundary alphas
    cal = {}
    for c in a.calibration: cal.update({kk: vv for kk, vv in json.loads(Path(c).read_text()).items() if kk.endswith("_alpha_at_role_median")})
    tpl = json.loads(Path(a.v1_template).read_text()); tpl = tpl.get("fields", tpl); n = tpl["numeric"]
    kw = dict(fraction=n["context_group_source_fraction"], group_strength=n["group_strength_times_alpha"], lambdas=tuple(n["role_lambda"]), pair_mode=n["pair_mode"], group_fraction=n["group_source_fraction"])
    probe = [fit[u][-1] for u in units[: a.n_fit_units]]; pool = CO.DonorPool.from_views(probe); gen = torch.Generator().manual_seed(a.seed)
    fams = [("GAUSS", {"GAUSS": cal["GAUSS_alpha_at_role_median"]}), ("GAUSS_a35", {"GAUSS": 0.35}), ("ROLE", None), ("ROLEDIR", {"ROLEDIR": cal["ROLEDIR_alpha_at_role_median"]})] + [(r, {r: cal[f"{r}_alpha_at_role_median"]}) for r in ("ANYDIR", "SAMEDIR", "COV", "SELFDIR") if f"{r}_alpha_at_role_median" in cal]
    for name, st in fams:
        recipe = "GAUSS" if name.startswith("GAUSS") else name; D, Dw = [], []
        for v in probe:
            x0 = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for _ in range(a.draws):
                vk, rec = CO.corrupt_view(v, recipe, gen, alpha=n["alpha"], n_targets=3, donor_pool=pool, strength=st, **kw)
                if not rec.effective: continue
                x1 = AL.actor_input_vectors(vk)
                for i in rec.targets:
                    if np.isnan(x0[i]).any() or np.isnan(x1[i]).any(): continue
                    dl = x1[i] - x0[i]; D.append(dl)
                    if roles[i] in mu: Dw.append(W @ dl)
        D, Dw = np.stack(D), np.stack(Dw)
        out["synthetic"][name] = {"n": int(len(D)), "strength": st, "energy_in_attack_subspace_raw": energy(D, basis_raw), "energy_in_attack_subspace_whitened": energy(Dw, basis_w),
                                  "energy_in_family_subspace_raw": {f: energy(D, fam_basis[f]) for f in fam_basis}}
        print(f"{name:10s} raw energy in attack subspace {out['synthetic'][name]['energy_in_attack_subspace_raw']:.3f}  whitened {out['synthetic'][name]['energy_in_attack_subspace_whitened']:.3f}  per family " + " ".join(f"{f}:{out['synthetic'][name]['energy_in_family_subspace_raw'][f]:.3f}" for f in fam_basis), flush=True)
    # (3) where does the attack subspace sit relative to the clean geometry? within-role clean principal subspace (top-k of the D_fit bank rows
    #     centred by role mean) and the between-role subspace (the 5 role means, centred -> 4 directions); energy of real and synthetic
    #     displacements in each, against the random baselines k/d and 4/d.
    Xb = np.stack(bank); rb = np.array(br); within = np.concatenate([Xb[rb == r] - Xb[rb == r].mean(0) for r in sorted(set(br))])
    clean_basis = pca(within, k)[0]; means = np.stack([Xb[rb == r].mean(0) for r in sorted(set(br))]); mc = means - means.mean(0)
    Q, _ = np.linalg.qr(mc.T); between = Q[:, : mc.shape[0] - 1].T
    out["clean_geometry"] = {"attack_subspace_energy_in_clean_within_role_subspace": float(np.mean(np.sum((basis_raw @ clean_basis.T) ** 2, axis=1))),
                             "attack_subspace_energy_in_between_role_subspace": float(np.mean(np.sum((basis_raw @ between.T) ** 2, axis=1))),
                             "between_role_dim": int(between.shape[0]), "random_baseline_between": between.shape[0] / d,
                             "real_energy_in_between_role_subspace": {f: energy(real[f], between) for f in real}, "real_energy_in_clean_within_role_subspace": {f: energy(real[f], clean_basis) for f in real},
                             "synthetic_energy_in_between_role_subspace": {}, "synthetic_energy_in_clean_within_role_subspace": {}}
    gen2 = torch.Generator().manual_seed(a.seed + 1)
    for name, st in fams:
        recipe = "GAUSS" if name.startswith("GAUSS") else name; D = []
        for v in probe[:60]:
            x0 = AL.actor_input_vectors(v)
            vk, rec = CO.corrupt_view(v, recipe, gen2, alpha=n["alpha"], n_targets=3, donor_pool=pool, strength=st, **kw)
            if not rec.effective: continue
            x1 = AL.actor_input_vectors(vk)
            for i in rec.targets:
                if not (np.isnan(x0[i]).any() or np.isnan(x1[i]).any()): D.append(x1[i] - x0[i])
        D = np.stack(D); out["clean_geometry"]["synthetic_energy_in_between_role_subspace"][name] = energy(D, between); out["clean_geometry"]["synthetic_energy_in_clean_within_role_subspace"][name] = energy(D, clean_basis)
    cg = out["clean_geometry"]
    print(f"attack subspace: energy in clean within-role top-{k} {cg['attack_subspace_energy_in_clean_within_role_subspace']:.3f}, in between-role ({between.shape[0]}-d) {cg['attack_subspace_energy_in_between_role_subspace']:.3f} (baseline {between.shape[0] / d:.3f})")
    print("real displacement energy in between-role subspace:", {f: round(v, 3) for f, v in cg["real_energy_in_between_role_subspace"].items()}, "| in clean within-role:", {f: round(v, 3) for f, v in cg["real_energy_in_clean_within_role_subspace"].items()})
    print("synthetic energy in between-role subspace:", {f: round(v, 3) for f, v in cg["synthetic_energy_in_between_role_subspace"].items()})
    print("synthetic energy in clean within-role subspace:", {f: round(v, 3) for f, v in cg["synthetic_energy_in_clean_within_role_subspace"].items()})
    out["seconds"] = round(time.time() - t0, 1); Path(a.out).write_text(json.dumps(out, indent=1))
    np.savez_compressed(Path(a.out).with_suffix(".npz"), basis_raw=basis_raw, basis_whitened=basis_w, clean_within_basis=clean_basis, between_role_basis=between, pooled_real_raw=pooled, explained_raw=ev_all, explained_whitened=ev_w, **{f"basis_{f}": fam_basis[f] for f in fam_basis})
    print("k", k, "explained raw", round(out["explained_pooled_raw_topk"], 3), "random baseline", round(k / d, 3)); print("real energy in pooled subspace raw:", {f: round(v, 3) for f, v in out["real_energy_in_pooled_subspace_raw"].items()})
    print("family subspace overlap raw:", {f: {g: round(x, 2) for g, x in v.items()} for f, v in out["family_subspace_overlap_raw"].items()}); return 0


if __name__ == "__main__":
    sys.exit(main())
