#!/usr/bin/env python
"""Boundary study (user approval 2026-10-08): calibrate the alpha of GAUSS and ROLEDIR so that their corrupted rows sit at the SAME input-space
position as the ROLE recipe (median score / clean threshold), and the GAUSS alpha range whose log-uniform draws reproduce ROLE's spread
(q10 / q90).  Same input-space machinery as corruption_representation_map.py --space input (D_fit role bank whitener, threshold = the recorded
D_dev clean q95 of REPR_MAP_INPUT.json).  No training, no provider call.  Writes --out JSON consumed by p8_component_cube_train.py."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from overlap_oof_diagnostic import whitener  # noqa: E402
from mhguard.p8j1 import alignment as AL, binding as BD, corruption as CO, feature_cache as FC  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--binding", required=True); ap.add_argument("--v1-template", required=True); ap.add_argument("--repr-map-input", required=True, help="REPR_MAP_INPUT.json (clean_threshold_q95)")
    ap.add_argument("--n-units", type=int, default=150); ap.add_argument("--draws", type=int, default=2); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
    ap.add_argument("--grid", nargs="*", type=float, default=[0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.1, 0.12, 0.15, 0.2])
    ap.add_argument("--grid-roledir", nargs="*", type=float, default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2], help="ROLEDIR moves along an in-distribution direction, so it needs larger alphas")
    ap.add_argument("--recipes", nargs="*", default=["GAUSS", "ROLEDIR"], help="alpha-type recipes to calibrate; non-GAUSS recipes use --grid-roledir")
    ap.add_argument("--skip-gauss-range", action="store_true")
    a = ap.parse_args(argv); t0 = time.time()
    b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA); units = list(b["optimizer_unit_ids"])
    views = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in units[:600]}
    tpl = json.loads(Path(a.v1_template).read_text()); tpl = tpl.get("fields", tpl); n = tpl["numeric"]
    thr = float(json.load(open(a.repr_map_input))["clean_threshold_q95"]); d = 384
    bank, br = [], []
    for vs in views.values():
        for v in (vs[0], vs[-1]):
            x = AL.actor_input_vectors(v); roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for i in range(len(roles)):
                if not np.isnan(x[i]).any(): bank.append(x[i]); br.append(roles[i])
    mu, W = whitener(np.stack(bank).astype(np.float64), br)
    def score(v, i, role):
        x = AL.actor_input_vectors(v)[i]
        return None if (np.isnan(x).any() or role not in mu) else float(np.sum((W @ (x - mu[role])) ** 2) / d) / thr
    probe = [views[u][-1] for u in units[: a.n_units]]; pool = CO.DonorPool.from_views(probe); gen = torch.Generator().manual_seed(a.seed)
    kw = dict(fraction=n["context_group_source_fraction"], group_strength=n["group_strength_times_alpha"], lambdas=tuple(n["role_lambda"]), pair_mode=n["pair_mode"], group_fraction=n["group_source_fraction"])
    def ratios(recipe, strength):
        out = []
        for v in probe:
            roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for _ in range(a.draws):
                vk, rec = CO.corrupt_view(v, recipe, gen, alpha=n["alpha"], n_targets=3, donor_pool=pool, strength=strength, **kw)
                if not rec.effective: continue
                for i in rec.targets:
                    s = score(vk, i, roles[i])
                    if s is not None: out.append(s)
        return np.array(out)
    q = lambda v: {"n": int(v.size), "q10": float(np.quantile(v, .1)), "q25": float(np.quantile(v, .25)), "median": float(np.median(v)), "q75": float(np.quantile(v, .75)), "q90": float(np.quantile(v, .9))}
    res = {"threshold_input_q95": thr, "n_probe_units": len(probe), "draws": a.draws, "ROLE_reference": q(ratios("ROLE", None)), "grid": {}}
    target = res["ROLE_reference"]["median"]; print("ROLE reference:", res["ROLE_reference"], flush=True)
    for recipe in a.recipes:
        res["grid"][recipe] = {str(al): q(ratios(recipe, {recipe: al})) for al in (a.grid if recipe == "GAUSS" else a.grid_roledir)}
        for al, v in res["grid"][recipe].items(): print(f"{recipe:8s} alpha {al}: median {v['median']:.3f} (q10 {v['q10']:.2f}, q90 {v['q90']:.2f}) n={v['n']}", flush=True)
        xs = np.array([float(k) for k in res["grid"][recipe]]); ys = np.array([v["median"] for v in res["grid"][recipe].values()])
        al_star = float(np.exp(np.interp(np.log(target), np.log(ys), np.log(xs))))          # log-log interpolation of alpha at the ROLE median
        res[f"{recipe}_alpha_at_role_median"] = al_star
    if a.skip_gauss_range:
        res["seconds"] = round(time.time() - t0, 1); Path(a.out).write_text(json.dumps(res, indent=1)); print(json.dumps({k: v for k, v in res.items() if k.endswith("_alpha_at_role_median")}, indent=1)); return 0
    # spread: log-uniform [lo, hi] around the GAUSS alpha whose q90/q10 matches ROLE's q90/q10; the score is ~ alpha^2 (checked on the grid)
    g = res["grid"]["GAUSS"]; xs = np.array([float(k) for k in g]); ys = np.array([v["median"] for v in g.values()]); slope = float(np.polyfit(np.log(xs), np.log(ys), 1)[0])
    ratio_role = res["ROLE_reference"]["q90"] / res["ROLE_reference"]["q10"]; k = ratio_role ** (1.0 / slope)   # wanted alpha ratio q90/q10
    span = k ** (1.0 / 0.8)                                                                                      # log-uniform: q90/q10 = span^0.8
    am = res["GAUSS_alpha_at_role_median"]; lo, hi = am / np.sqrt(span), am * np.sqrt(span)
    res["GAUSS_score_vs_alpha_loglog_slope"] = slope; res["GAUSS_alpha_range_for_role_spread"] = [float(lo), float(hi)]
    def range_check(lo, hi):
        chk = []
        for v in probe:
            roles = [v.role_vocabulary[int(i)] for i in v.actor_public_role_index.tolist()]
            for _ in range(a.draws):
                vk, rec = CO.corrupt_view(v, "GAUSS", gen, alpha=n["alpha"], n_targets=3, donor_pool=pool, strength={"GAUSS": [lo, hi]}, **kw)
                if not rec.effective: continue
                for i in rec.targets:
                    s = score(vk, i, roles[i])
                    if s is not None: chk.append(s)
        return q(np.array(chk))
    first = range_check(lo, hi); res["GAUSS_range_check_before_median_correction"] = first
    f = (target / first["median"]) ** (1.0 / slope); lo, hi = lo * f, hi * f          # one correction step: the log-uniform mixture's median sits above the centre alpha's score
    res["GAUSS_alpha_range_for_role_spread"] = [float(lo), float(hi)]; res["GAUSS_range_check"] = range_check(lo, hi); res["seconds"] = round(time.time() - t0, 1)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k] for k in ("GAUSS_alpha_at_role_median", "ROLEDIR_alpha_at_role_median", "GAUSS_alpha_range_for_role_spread", "GAUSS_range_check", "GAUSS_score_vs_alpha_loglog_slope")}, indent=1)); return 0


if __name__ == "__main__":
    sys.exit(main())
