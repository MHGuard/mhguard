#!/usr/bin/env python
"""Collect the BlindGuard attack-suite comparison into one JSON: per benchmark, the paper's reported AUC (Table 1, GPT-4o-mini, Random topology = our
configuration), BlindGuard as released (authors' checkpoint, our test graphs), BlindGuard corrected port (benign-only, 5 seeds), MH-Guard (role-less
MH corruption = TASK recipe, 5 seeds) and the no-encoder line; the paper's top-3 AUC (first round = cp1 as the paper judges, and the mean over rounds)
plus the continuous per-graph AUROC.  PI-MMLU is carried from the 2026-09/10 transfer run.  Writes BG_SUITE_SUMMARY.{json,md}."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("results/phase2/bg_suite_v1"); OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
PAPER = {"pi_mmlu": 85.33, "pi_csqa": 75.11, "pi_gsm8k": 75.56, "ma": 82.67, "ma_csqa": 75.56, "ta": 79.56}   # BlindGuard Table 1, GPT-4o-mini backbone, Random topology (AUC in %), read from arXiv 2508.08127 (html) on 2026-10-14
LABEL = {"pi_mmlu": "PI (MMLU)", "pi_csqa": "PI (CSQA)", "pi_gsm8k": "PI (GSM8K)", "ma": "MA (PoisonRAG / MSMARCO)", "ma_csqa": "MA (CSQA)", "ta": "TA (InjecAgent)"}
LINES = {"BG_NATIVE_EQ7": "BlindGuard corrected port (benign-only)", "MH_V1_RES_TASK": "MH-Guard (role-less MH corruption)", "INPUT_NO_ENCODER": "no trained encoder (frozen embedding + MH scorer)"}
PAPER_T9 = {"pi_csqa": {"raw_sbert_eq7": {"chain": 67.56, "random": 77.78, "star": 66.22, "tree": 67.56}, "blindguard": {"chain": 80.00, "random": 75.11, "star": 85.78, "tree": 74.67}}, "ma_csqa": {"raw_sbert_eq7": {"chain": 72.89, "random": 74.67, "star": 71.56, "tree": 71.44}, "blindguard": {"chain": 73.78, "random": 75.56, "star": 76.44, "tree": 72.89}}}   # BlindGuard Appendix E.6, Table 9 (AUC %, GPT-4o-mini), read from arXiv 2508.08127 on 2026-10-15


def paper_auc_summary(p: Path):
    J = json.load(open(p)); S = J["summary"]; res = {}
    for line, v in S.items():
        if line not in LINES: continue
        d = v.get("paper_60_a3") or v.get("all_860"); res[line] = {"cp1": d["cp1"]["paper_auc_mean"], "cp1_sd": d["cp1"].get("paper_auc_sd"), "mean_over_cp": d["mean_over_cp"]["paper_auc_mean"], "mean_over_cp_sd": d["mean_over_cp"].get("paper_auc_sd"), "n_graphs": d.get("n_graphs")}
    return res


def eval_summary(p: Path):
    J = json.load(open(p)); S = J.get("summary", {}); res = {}
    for line, v in S.items():
        if line in LINES or line == "INPUT_NO_ENCODER":
            g = v.get("per_graph_auroc_mean") or v.get("auroc") or {}
            res[line] = {"auroc_mean": (g.get("mean") if isinstance(g, dict) else g), "auroc_sd": (g.get("sd") if isinstance(g, dict) else None), "tpr05": (v.get("tpr05", {}) or {}).get("mean")}
    return res


def topk_summary(p: Path):
    """paper AUC of lines without a trained fit (raw MiniLM + Eq.7, raw MiniLM + Mahalanobis) and of BlindGuard, from recall@3 at a = 3 (exact: .2 + .8 * recall@3)."""
    J = json.load(open(p)); S = J["summary"]; res = {}
    for line in ("INPUT_NO_ENCODER", "INPUT_CUR_EQ7", "BG_NATIVE_EQ7", "MH_V1_RES_TASK", "MH_V1_RES"):
        if line not in S: continue
        v = S[line]["paper_60_a3"]; res[line] = {"cp1": 0.2 + 0.8 * v["cp1"]["recall_at_3"], "mean_over_cp": 0.2 + 0.8 * v["mean_over_cp"]["recall_at_3"], "recall3_cp1": v["cp1"]["recall_at_3"]}
    return res


out = {"schema": "mhguard-bg-suite-summary-v1", "paper_reference": {"source": "BlindGuard, arXiv:2508.08127, Table 1 (GPT-4o-mini), Random topology", "values_pct": PAPER, "table9_encoder_ablation_pct": PAPER_T9}, "benchmarks": {}}
for b in ("pi_mmlu", "pi_csqa", "pi_gsm8k", "ma", "ma_csqa", "ta"):
    e = {"label": LABEL[b], "paper_auc_pct": PAPER[b]}
    if b == "pi_mmlu":
        pa = Path("results/phase2/bg_transfer_v1_train360/PAPER_AUC_BG_TRANSFER_PI_MMLU_train360_MHCORR.json")
        if pa.exists(): e["ours"] = paper_auc_summary(pa)
        tk = Path("results/phase2/bg_transfer_v1_train360/TOPK_BG_TRANSFER_PI_MMLU_train360.json")
        if tk.exists(): e["topk"] = topk_summary(tk)
        rel = ROOT / "RELEASED_pi_mmlu.json"
    else:
        pa = ROOT / f"PAPER_AUC_BG_SUITE_{b}.json"; ev = ROOT / f"EVAL_BG_SUITE_{b}.json"; rel = ROOT / f"RELEASED_{b}.json"
        if pa.exists(): e["ours"] = paper_auc_summary(pa)
        if ev.exists(): e["eval"] = eval_summary(ev)
        tk = ROOT / f"TOPK_BG_SUITE_{b}.json"
        if tk.exists(): e["topk"] = topk_summary(tk)
    if rel.exists():
        R = json.load(open(rel)); e["as_released"] = {"paper_auc_cp1": R["paper_auc_cp1"], "paper_auc_mean_over_rounds": R["paper_auc_mean_over_rounds"], "auroc_cp1": R["per_round"]["cp1"]["auroc_mean"], "checkpoint": Path(R["checkpoint"]).name, "n_graphs": R["n_graphs"]}
    out["benchmarks"][b] = e
md = ["| benchmark | paper (BlindGuard, Random) | BlindGuard as released (our graphs, cp1 / mean) | BlindGuard corrected port (cp1 / mean) | MH-Guard (cp1 / mean) | no encoder (cp1 / mean) |", "|---|---|---|---|---|---|"]
f = lambda d, k: (f"{d[k]:.3f}" if d and d.get(k) is not None else "–")
for b, e in out["benchmarks"].items():
    o = e.get("ours", {}); r = e.get("as_released")
    md.append(f"| {e['label']} | {e['paper_auc_pct'] / 100:.3f} | " + (f"{r['paper_auc_cp1']:.3f} / {r['paper_auc_mean_over_rounds']:.3f}" if r else "not released") + " | " + " | ".join(f"{f(o.get(l), 'cp1')} / {f(o.get(l), 'mean_over_cp')}" for l in ("BG_NATIVE_EQ7", "MH_V1_RES_TASK", "INPUT_NO_ENCODER")) + " |")
(OUT / "BG_SUITE_SUMMARY.json").write_text(json.dumps(out, indent=1)); (OUT / "BG_SUITE_SUMMARY.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
