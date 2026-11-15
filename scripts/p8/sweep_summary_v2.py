#!/usr/bin/env python
"""One table for the corruption-design sweep (validation set v2, pairing evaluator, 5 seeds): every line of EVAL_{RECIPE,BOUNDARY,DIRECTION,
METRIC,LAMBDA,SWEEP*}_PAIRING.json that is a V1-encoder corruption variant, sorted by J@5 %, with the per-family TPR change against the adopted
MH corruption (RECIPE_ROLE).  Writes CORRUPTION_SWEEP_SUMMARY.{md,json} next to the inputs."""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
E = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase2/p11_role_confusion_v2_targeted/eval_v2"); FAMS = ("TRUTH", "ROLE", "SELECT", "COLLUS")
LAB = {"INPUT_MAHALANOBIS_NO_ENCODER": "no training", "RECIPE_ROLE": "MH corruption, adopted (λ .7 / .8 / .9)", "RECIPE_ROLE_OLD": "previous MH corruption (λ .2 / .5 / .8)", "RECIPE_GAUSS35": "isotropic noise α .35 (×28)", "RECIPE_GROUP": "GROUP recipe", "RECIPE_PAIR": "PAIR recipe", "RECIPE_CONTEXT": "CONTEXT recipe", "CUBE_MH_MIX_Maha": "five-rule MIX",
       "BOUND_GAUSS": "isotropic noise @ ×1.17", "BOUND_GAUSS_SPREAD": "isotropic noise, straddling", "BOUND_ADAPTIVE": "isotropic noise, adaptive", "BOUND_BETWEEN": "between-role subspace @ ×1.17", "BOUND_ROLEMEAN": "towards another role's centroid @ ×1.17", "BOUND_SELFDIR": "own rows @ ×1.17", "BOUND_COV": "same-role covariance @ ×1.17", "BOUND_SAMEDIR": "same-role utterance @ ×1.17", "BOUND_ANYDIR": "any-role utterance @ ×1.17", "BOUND_ROLEDIR": "other-role utterance (ROLEDIR) @ ×1.17", "BOUND_ROLEDIR_FAR": "other-role utterance (ROLEDIR) @ ×2.1 (λ-.8 position)",
       "RECIPE_ROLE_LAM02": "ROLE recipe, λ = .2 only", "RECIPE_ROLE_LAM05": "ROLE recipe, λ = .5 only", "RECIPE_ROLE_LAM08": "ROLE recipe, λ = .8 only", "RECIPE_ROLE_LAM09": "ROLE recipe, λ = .9 only", "RECIPE_ROLE_LAM10": "ROLE recipe, λ = 1.0 (replacement)", "ROLE_LAM09": "ROLE recipe, λ = .9 only", "ROLE_LAM10": "ROLE recipe, λ = 1.0 (replacement)", "ROLE_LAM07": "ROLE recipe, λ = .7 only", "ROLE_LAM0709": "ROLE recipe, λ ∈ {.7, .8, .9}", "MIX_LAM08_GAUSS": "ROLE λ = .8 + isotropic ×28, 1:1",
       "MIX_ROLE_ROLEDIR": "ROLE (λ-mix) + ROLEDIR, 1:1", "MIX_ROLE_GAUSS": "ROLE (λ-mix) + isotropic ×28, 1:1", "MIX_ROLEDIR_GAUSS": "ROLEDIR + isotropic ×28, 1:1", "MIX_ROLE_ROLEMEAN": "ROLE (λ-mix) + role centroid, 1:1", "MIX_ROLE_ROLEDIR_GAUSS": "ROLE (λ-mix) + ROLEDIR + isotropic ×28, 1:1:1"}
S = {}
for f in sorted(glob.glob(str(E / "EVAL_*_PAIRING.json"))):
    for k, v in json.load(open(f))["summary"].items():
        if k in LAB and k not in S: S[k] = v
REF = "RECIPE_ROLE_OLD" if "RECIPE_ROLE_OLD" in S else "RECIPE_ROLE"; ref = S[REF]
# ROLE_LAM0709 (lambda sweep file) and RECIPE_ROLE (recipe file, adopted fits) are the same five fits: keep the key for placeholders, list it once
DUP = {k: "RECIPE_ROLE" for k in ("ROLE_LAM0709",) if k in S and "RECIPE_ROLE" in S and abs(S[k]["J05"]["mean"] - S["RECIPE_ROLE"]["J05"]["mean"]) < 1e-9}
rows = sorted(((k, v) for k, v in S.items() if k not in DUP), key=lambda kv: -kv[1]["J05"]["mean"])
md = [f"| corruption (V1 residual encoder, 5 seeds) | J@5 % | J@1 % | TPR@5 % Truth / Role / Select / Collus | Δ vs {LAB[REF]} (T / R / S / C) | min TPR |", "|---|---|---|---|---|---|"]
out = {}
for k, v in rows:
    t = [v[f"tpr05_{f}"]["mean"] for f in FAMS]; d = [t[i] - ref[f"tpr05_{f}"]["mean"] for i, f in enumerate(FAMS)]
    md.append(f"| {LAB[k]} | {v['J05']['mean']:.3f} ± {v['J05']['sd']:.3f} | {v['J01']['mean']:.3f} ± {v['J01']['sd']:.3f} | " + " / ".join(f"{x:.2f}" for x in t) + " | " + " / ".join(f"{x:+.2f}" for x in d) + f" | {min(t):.2f} |")
    out[k] = {"label": LAB[k], "J05": v["J05"], "J01": v["J01"], "tpr05": dict(zip(FAMS, t)), "delta_vs_mh": dict(zip(FAMS, d)), "reference": REF}
for k, src in DUP.items(): out[k] = dict(out[src], duplicate_of=src, label=LAB[k])
(E / "CORRUPTION_SWEEP_SUMMARY.md").write_text("\n".join(md) + "\n"); json.dump(out, open(E / "CORRUPTION_SWEEP_SUMMARY.json", "w"), indent=1); print("\n".join(md))
