#!/usr/bin/env python
"""Paired per-row scores for the amplification-curve figure (user order 2026-10-07): for every D_dev row, the input-space Mahalanobis
score (frozen MiniLM history mean, D_fit role bank) and the score under each given encoder fit (own D_fit bank); plus the same pair for
synthetic twins of the D_fit clean views per MIX recipe (and BGNOISE = GAUSS at .8).  Evaluator-side, descriptive; saves one npz + json."""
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
SHORT = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH", __import__("os").environ.get("MHGUARD_ROLE_FAMILY_ID", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1"): "ROLE", "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECT", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUS"}
RECIPES = ("GAUSS", "ROLE", "PAIR", "CONTEXT", "GROUP", "BGNOISE")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", required=True); ap.add_argument("--fit-dirs", nargs="+", required=True); ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--n-fit-units", type=int, default=300); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--seed", type=int, default=11); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv); d = 384
    full = json.loads(Path(a.full_search).read_text()); labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"]))
    snap = FC.load_snapshot(Path(full["ddev_snapshot_path"])); views = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA); allfit = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in list(b["optimizer_unit_ids"])[:600]}
    bank, br = [], []
    for vs in allfit.values():
        for v in (vs[0], vs[-1]):
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for i in range(len(roles)):
                if not np.isnan(x[i]).any(): bank.append(x[i]); br.append(roles[i])
    mu, W = whitener(np.stack(bank).astype(np.float64), br)
    sin = lambda x, r: (np.nan if (np.isnan(x).any() or r not in mu) else float(np.sum((W @ (x - mu[r])) ** 2) / d))
    encs = {nm: Encoder(Path(fd), a.device, d) for fd, nm in zip(a.fit_dirs, a.names)}
    def enc_scores(v):
        out = {}
        for nm, E in encs.items():
            z, sc, roles = E.enc(v); out[nm] = [E.maha(z[i], roles[i]) if (sc[i] and roles[i] in E.mu) else np.nan for i in range(len(roles))]
        return out
    # ---- D_dev rows
    grp, cps, x_in, y = [], [], [], {nm: [] for nm in encs}
    for uid in sorted(views):
        cond = labels.condition(uid)
        for v in views[uid]:
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]; cp = int(v.checkpoint_index); es = enc_scores(v)
            for i, act in enumerate(v.actor_ids):
                if cond == CLEAN: g = "clean"
                elif labels.label(uid, act, cp): g = SHORT[cond]
                else: continue
                grp.append(g); cps.append(cp); x_in.append(sin(x[i], roles[i]))
                for nm in encs: y[nm].append(es[nm][i])
    # ---- synthetic twins (D_fit clean, last view)
    n = next(iter(encs.values())).job.numeric; gen = torch.Generator().manual_seed(a.seed); fit = dict(list(allfit.items())[: a.n_fit_units]); pool = CO.DonorPool.from_views([vs[-1] for vs in fit.values()])
    for u, vs in fit.items():
        v = vs[-1]; roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
        for r in RECIPES:
            rq, st = ("GAUSS", {"GAUSS": 0.8}) if r == "BGNOISE" else (r, None)
            vk, rec = CO.corrupt_view(v, rq, gen, alpha=n.alpha, donor_pool=pool, fraction=n.context_group_source_fraction, group_strength=n.group_strength_times_alpha, lambdas=tuple(n.role_lambda), pair_mode=n.pair_mode, group_fraction=n.group_source_fraction, strength=st)
            if not rec.effective: continue
            xk = AL.actor_input_vectors(vk); es = enc_scores(vk)
            for i in rec.targets:
                grp.append(f"syn_{r}"); cps.append(-1); x_in.append(sin(xk[i], roles[i]))
                for nm in encs: y[nm].append(es[nm][i])
    grp = np.array(grp); x_in = np.array(x_in, float); Y = {nm: np.array(v, float) for nm, v in y.items()}
    thr_in = float(np.nanquantile(x_in[grp == "clean"], 0.95)); thr = {nm: float(np.nanquantile(Y[nm][grp == "clean"], 0.95)) for nm in encs}
    summ = {"threshold_input": thr_in, "threshold_encoder": thr, "rescued_hidden_rows": {}, "lost_detected_rows": {}}
    for nm in encs:
        summ["rescued_hidden_rows"][nm] = {}; summ["lost_detected_rows"][nm] = {}
        for g in ("TRUTH", "ROLE", "SELECT", "COLLUS"):
            m = (grp == g) & ~np.isnan(x_in) & ~np.isnan(Y[nm]); hid = m & (x_in <= thr_in); det = m & (x_in > thr_in)
            summ["rescued_hidden_rows"][nm][g] = {"n_hidden": int(hid.sum()), "share_rescued": float(np.mean(Y[nm][hid] > thr[nm])) if hid.any() else None}
            summ["lost_detected_rows"][nm][g] = {"n_detected": int(det.sum()), "share_lost": float(np.mean(Y[nm][det] <= thr[nm])) if det.any() else None}
    out = Path(a.out); out.write_text(json.dumps(summ, indent=1)); np.savez_compressed(out.with_suffix(".npz"), group=grp, cp=np.array(cps), x_input=x_in, **{f"y_{nm}": Y[nm] for nm in encs})
    print(json.dumps(summ, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
