#!/usr/bin/env python
"""Per-row scores for the ROC-plane figure (user order 2026-10-08): replicate 0 of four lines on P8 D_dev, same scoring as
p8_metric_pairing_eval.py (raw score + OOF semantic p-value with the unchanged ladder).  Lines: MH-Guard (CUBE_MH_MIX_Maha),
BlindGuard original (CUBE_BG_noise_Eq7), BlindGuard + MH encoder + scorer (CUBE_MH_noise_Maha), G-Safeguard (REF_G_SAFEGUARD).
Writes one npz: unit, task, cond, actor, cp, label, and raw_<line>, p_<line> per line (NaN = abstention).  No training, no provider call."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from p8_component_cube_eval import rows_for  # noqa: E402
from p8_metric_pairing_eval import oof_pvalues  # noqa: E402
from corruption_overlap_evidence import Encoder  # noqa: E402
from bg_transfer_evaluate import eq7  # noqa: E402
from mhguard.p8j1 import comparators as CP, feature_cache as FC, labels as LB  # noqa: E402
from mhguard.view_v2 import adapters as AD  # noqa: E402
from mhguard.view_v2.scoring import score_bg, score_gs  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--full-search", required=True); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", required=True)
    ap.add_argument("--v1-fit-dir", required=True); ap.add_argument("--bg-fit-dir", required=True); ap.add_argument("--v1noise-fit-dir", required=True); ap.add_argument("--gs-fit-dir", required=True); a = ap.parse_args(argv)
    full = json.loads(Path(a.full_search).read_text()); fold_map = json.loads(Path(full["fold_map_path"]).read_text())
    labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"])); snap = FC.load_snapshot(Path(full["ddev_snapshot_path"]))
    views = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}; views_by_id = {v.view_id: (u, v) for u in views for v in views[u]}
    from p8_component_cube_eval import meta_rows, calibration_pool_meta
    meta = meta_rows(views, labels) + calibration_pool_meta(full, labels); keep = np.array([not m.get("calibration_only") for m in meta])
    d = 384; out = {"unit": np.array([m["unit"] for m in meta])[keep], "task": np.array([m["task"] for m in meta])[keep], "cond": np.array([m["cond"] for m in meta])[keep], "actor": np.array([m["actor"] for m in meta])[keep],
                    "cp": np.array([m["cp"] for m in meta])[keep], "label": np.array([m["label"] for m in meta])[keep]}
    def put(name, cid, sid, score):
        rows = rows_for(meta, score, cid, sid, 0); p = oof_pvalues(rows, fold_map)
        out[f"raw_{name}"] = np.array([np.nan if s is None else float(s) for s in score])[keep]; out[f"p_{name}"] = np.array([np.nan if v is None else float(v) for v in p])[keep]; print(name, "done", flush=True)
    def encoded(E):
        enc = {}
        def get(m):
            k = id(m["view"])
            if k not in enc: enc[k] = E.enc(m["view"])
            return enc[k]
        return get
    E = Encoder(Path(a.v1_fit_dir), a.device, d); get = encoded(E); put("MH", E.candidate, "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", [E.maha(get(m)[0][m["i"]], m["role"]) if (get(m)[1][m["i"]] and m["role"] in E.mu) else None for m in meta])
    E = Encoder(Path(a.v1noise_fit_dir), a.device, d); get = encoded(E); put("BG_MHencscorer", E.candidate, "ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE", [E.maha(get(m)[0][m["i"]], m["role"]) if (get(m)[1][m["i"]] and m["role"] in E.mu) else None for m in meta])
    E = Encoder(Path(a.bg_fit_dir), a.device, d); c = {}
    def s_bg(m):
        k = id(m["view"])
        if k not in c: c[k] = list(score_bg(E.model, AD.adapt_bg_per_checkpoint_v2(m["view"]), m["view"], a.device).score)
        x = c[k][m["i"]]; return None if x is None else float(x)
    put("BG", E.candidate, "BG_EQ7_CONTEXTUAL", [s_bg(m) for m in meta])
    fd = Path(a.gs_fit_dir); rec = json.loads((fd / "RUN_RECORD.json").read_text()); rc = rec["realized_config"]
    from mhguard.view_v2.models_v2 import GSafeguardPaperPort
    g = GSafeguardPaperPort(dim=d, hidden=int(rc["hidden"]), heads=int(rc["heads"]), layers=int(rc["layers"]), dropout=float(rc["dropout"])).to(a.device)
    g.load_state_dict(torch.load(fd / "best.pt", map_location="cpu", weights_only=True)["model"]); g.eval()
    recs = [score_gs(g, v, a.device) for u in sorted(views) for v in views[u]]
    rows = CP.rows_from_score_records(recs, views_by_id, labels, method_id="NATIVE_G_SAFEGUARD", replicate_id=0, numeric_id="C01", scorer_id="GS_SIGMOID")["GS_SIGMOID"]
    lut = {(r["unit_id"], r["actor_id"], int(r["checkpoint"])): r["raw_sem"] for r in rows}; put("GS", "NATIVE_G_SAFEGUARD", "GS_SIGMOID", [lut.get((m["unit"], m["actor"], m["cp"])) for m in meta])
    np.savez_compressed(a.out, **out); print("written", a.out, {k: v.shape for k, v in out.items() if k.startswith("raw_")}); return 0


if __name__ == "__main__":
    sys.exit(main())
