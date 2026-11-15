#!/usr/bin/env python
"""Week-1 evaluator: score frozen fits on the validation split with the ratified metrics (week1_common) and, optionally, dump the
per-(unit, agent, round) raw scores and OOF p-values with ids (needed for the per-protocol TPR).  Lines are given as
NAME:TYPE:DIR[,DIR...] with TYPE in {mh, bg_eq7, bg_maha, gs}; the frozen input is added with --input-scorers (all registered
scorers on the frozen embedding, the no-encoder line of the component-replacement grid).  No training, no provider call."""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from week1_common import Validation, summarise, load_encoder, SC, AL, whitener, D  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", default=None); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", required=True)
    ap.add_argument("--line", action="append", default=[], help="NAME:TYPE:DIR[,DIR...] (repeatable)"); ap.add_argument("--input-scorers", action="store_true"); ap.add_argument("--dump-rows", default=None, help="npz path for per-row scores/p-values of the mh lines")
    a = ap.parse_args(argv)
    V = Validation(a.full_search, a.binding); out = {"lines": {}, "summary": {}}; dump = {}
    if a.dump_rows:
        dump.update({"unit": np.array([m["unit"] for m in V.meta]), "actor": np.array([m["actor"] for m in V.meta]), "cp": np.array([m["cp"] for m in V.meta]), "cond": np.array([m["cond"] for m in V.meta]), "label": np.array([m["label"] for m in V.meta]), "role": np.array([m["role"] for m in V.meta])})
    for spec in a.line:
        name, typ, dirs = spec.split(":", 2); recs = []
        for k, d in enumerate(dirs.split(",")):
            t0 = time.time(); fd = Path(d)
            if typ in ("mh", "bg_maha"):
                E = load_encoder(fd, a.device); score = V.mh_scores(E); r = V.evaluate(score, E.candidate, "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", E.replicate, with_rows=bool(a.dump_rows and typ == "mh"))
            elif typ == "bg_eq7":
                E = load_encoder(fd, a.device); score = V.bg_eq7_scores(E, a.device); r = V.evaluate(score, E.candidate, "BG_EQ7_CONTEXTUAL", E.replicate)
            elif typ == "gs":
                score = V.gs_scores(fd, a.device, rep=k); r = V.evaluate(score, "NATIVE_G_SAFEGUARD", "GS_SIGMOID", k)
            else: raise SystemExit(f"unknown type {typ}")
            r["fit_dir"] = str(fd)
            if "rows" in r:
                dump[f"raw_{name}_r{r['replicate']}"] = np.array(r["rows"]["raw"]); dump[f"p_{name}_r{r['replicate']}"] = np.array(r["rows"]["p"]); del r["rows"]
            recs.append(r); print(f"{name} [{typ}] {fd.name}: J05 {r['J05']:.3f} J01 {r['J01']:.3f} AUC {r['paper_auc_mean4']:.3f} AUROC {r['pooled_auroc'].get('mean4', float('nan')):.3f} ({time.time() - t0:.0f}s)", flush=True)
        out["lines"][name] = recs; out["summary"][name] = summarise(recs)
    if a.input_scorers:
        bank, br = V.input_bank(); xin = V.input_vectors(); scorers = SC.fit_all_scorers(bank, br, 0)
        mu, W = whitener(bank, br); roles_ok = set(mu)
        for sid, sc in scorers.items():
            score = [None if (np.isnan(xin(m)).any() or m["role"] not in roles_ok) else sc.score(xin(m), m["role"])[0] for m in V.meta]
            r = V.evaluate(score, "INPUT_MINILM_MEAN", sid, 0); out["lines"][f"INPUT_{sid}"] = [r]; out["summary"][f"INPUT_{sid}"] = summarise([r]); print(f"INPUT {sid}: J05 {r['J05']:.3f} J01 {r['J01']:.3f} AUC {r['paper_auc_mean4']:.3f}", flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(a.out, "w"), indent=1)
    if a.dump_rows: np.savez_compressed(a.dump_rows, **dump); print("rows dumped", a.dump_rows)
    print("written", a.out); return 0


if __name__ == "__main__":
    sys.exit(main())
