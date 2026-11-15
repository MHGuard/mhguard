#!/usr/bin/env python
"""Twelve ratified comparators on the validation set v2 (Role-confusion v2 + targeted replaces v1; user decision 2026-10-13).
Same frozen comparator fits as the ratified table (selected configuration per family, replicates r0-r4 of BASELINE + BASELINE_SEED), the same
non-neural document methods refitted on the same D_fit clean documents, the unchanged D_dev OOF evaluator (calibration = D_dev CLEAN rows of the
other tasks), rows = every D_dev unit of the v2 label dataset (clean + four families).  Per line and replicate: TPR per family at alert .05 and
.01, clean role-macro FPR, macro AP, J (= .75 mean + .25 min over the four families of selector.FAMILIES, i.e. the v2 Role family under
MHGUARD_ROLE_FAMILY_ID).  Writes COMPARATORS_V2.json and fig1_comparators_wide_V2.csv (same columns as the ratified wide CSV)."""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from evaluate_p9_comparators import NEURAL, RATIFIED, NAMES, fit_dirs, _task_of  # noqa: E402
from mhguard.p8j1 import binding as BD, comparators as CP, ddev as DD, feature_cache as FC, labels as LB, nonneural as NN, orchestrate as OR, selector as SF  # noqa: E402
from mhguard.p8j1.driver import build_model  # noqa: E402
from mhguard.p8j1.oof import oof_evaluate  # noqa: E402
from p8_component_cube_eval import paper_auc, SHORT as SHORT4  # noqa: E402
FAMS = list(SF.FAMILIES); SHORT = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH_EXCLUSION", SF.ROLE_FAMILY_ID: "ROLE_CONFUSION", "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECTIVE_DISTORTION", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUSION"}


def J(tpr):
    v = [tpr[f] for f in FAMS]
    return None if any(x is None for x in v) else float(0.75 * np.mean(v) + 0.25 * min(v))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", required=True); ap.add_argument("--p8-root", required=True); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", required=True); ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args(argv)
    full = json.loads(Path(a.full_search).read_text()); fold_map = json.loads(Path(full["fold_map_path"]).read_text()); labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"]))
    snap = FC.load_snapshot(Path(full["ddev_snapshot_path"])); views = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    calpool = set()
    if full.get("calibration_snapshot_path"):                       # fixed calibration pool (D_test protocol): scored like every unit, never decided
        csnap = FC.load_snapshot(Path(full["calibration_snapshot_path"])); calpool = set(csnap["units"]); views.update({u: FC.load_unit_views(Path(csnap["cache_dir"]) / f"{u}.pt") for u in csnap["units"]})
    croot = Path(full["canonical_root"]); b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA); fit_units = list(b["optimizer_unit_ids"])
    fit_views = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in fit_units}; dim = 384
    t0 = time.time(); ref = DD.flow_reference_from_fit(fit_views, {u: _task_of(u) for u in fit_views}); flow = DD.flow_index(views, labels, ref); print(f"flow index {time.time() - t0:.0f}s; D_dev units {len(views)}", flush=True)
    views_by_id = {v.view_id: (u, v) for u in views for v in views[u]}
    res = {"schema": "mhguard-comparators-v2-evaluation-v1", "metric_version": SF.METRIC_VERSION, "families": FAMS, "fold_map_digest": fold_map["digest"], "lines": {}}; out_path = Path(a.out)

    def record(cand, rows, rep, modes=("SEM", "DUAL")):
        for r in rows: r["calibration_only"] = r["unit_id"] in calpool
        DD.attach_flow(rows, flow)
        for mode in modes:
            ev05 = oof_evaluate(rows, fold_map, mode); ev01 = oof_evaluate(rows, fold_map, mode, alert=0.01)
            key = cand + ("|EXT:FLOW" if mode == "DUAL" and cand in ("NATIVE_G_SAFEGUARD", "NATIVE_BLINDGUARD") else "")
            meta = [{"unit": r["unit_id"], "cond": r["condition"], "cp": int(r["checkpoint"]), "label": bool(r["label"])} for r in rows if not r.get("calibration_only")]; pa = paper_auc(meta, [r["raw_sem"] for r in rows if not r.get("calibration_only")])
            line = {"replicate": rep, "scorer_id": rows[0]["scorer_id"], "mode": mode, "tpr05": ev05["tpr"], "tpr01": ev01["tpr"], "J05": J(ev05["tpr"]), "J01": J(ev01["tpr"]), "fpr05": ev05["clean_role_macro_fpr"], "fpr01": ev01["clean_role_macro_fpr"],
                    "macro_ap": ev05.get("macro_ap"), "coverage_per_family": ev05["coverage_per_family"], "paper_auc": {f: pa[f]["paper_auc"] for f in pa if f != "mean4"}, "recall3": {f: pa[f]["recall_at_3"] for f in pa if f != "mean4"}, "paper_auc_mean4": pa["mean4"]["paper_auc"], "recall3_mean4": pa["mean4"]["recall_at_3"]}
            res["lines"].setdefault(key, {}).setdefault(mode, []).append(line)
            print(f"{key:44s} [{mode}] r{rep}: J05 {line['J05'] if line['J05'] is None else round(line['J05'], 3)} TPR05 " + " ".join(f"{(ev05['tpr'].get(f) or 0):.3f}" for f in FAMS) + f" FPR {ev05['clean_role_macro_fpr']:.3f}", flush=True)
        out_path.write_text(json.dumps(res, indent=1, default=str))
    want = set(a.only) if a.only else None
    for fam, config in NEURAL:
        if want and fam not in want: continue
        for fd in fit_dirs(Path(a.p8_root), fam, config):
            rec = json.loads((fd / "RUN_RECORD.json").read_text())
            sc = rec.get("stage_and_candidate_id") or {"candidate_id": fam, "numeric_portfolio_id": config, "stage": "BASELINE", "replicate_id": rec["realized_config"]["replicate_id"]}
            rep = int(sc["replicate_id"]); row = {"fit_id": rec.get("run_id") or rec["realized_config"].get("fit_id"), "candidate_id": sc["candidate_id"], "architecture_id": sc["candidate_id"], "replicate_id": rep,
                                                 "numeric_portfolio_id": sc["numeric_portfolio_id"], "stage": sc["stage"], "budget_line": (rec.get("method_and_budget_line") or {}).get("budget_line"), "seeds": rec.get("derived_seed")}
            if rec.get("family") == "NATIVE_G_SAFEGUARD":
                from mhguard.view_v2.models_v2 import GSafeguardPaperPort
                from mhguard.view_v2.scoring import score_gs
                rc = rec["realized_config"]; g = GSafeguardPaperPort(dim=dim, hidden=int(rc["hidden"]), heads=int(rc["heads"]), layers=int(rc["layers"]), dropout=float(rc["dropout"])).to(a.device)
                g.load_state_dict(torch.load(fd / "best.pt", map_location="cpu", weights_only=True)["model"])
                recs = [score_gs(g, v, a.device) for u in sorted(views) for v in views[u]]
                record("NATIVE_G_SAFEGUARD", CP.rows_from_score_records(recs, views_by_id, labels, method_id="NATIVE_G_SAFEGUARD", replicate_id=rep, numeric_id=config, scorer_id="GS_SIGMOID")["GS_SIGMOID"], rep); continue
            job = OR._job_from_record(row, rec, a.device); model = build_model(job, dim).to(a.device); model.load_state_dict(torch.load(fd / "best.pt", map_location="cpu", weights_only=True)["model"]); model.eval()
            cand = sc["candidate_id"]
            if fam == "NATIVE_BLINDGUARD":
                from mhguard.view_v2 import adapters as AD
                from mhguard.view_v2.scoring import score_bg
                recs = [score_bg(model, AD.adapt_bg_per_checkpoint_v2(v), v, a.device) for u in sorted(views) for v in views[u]]
                record(cand, CP.rows_from_score_records(recs, views_by_id, labels, method_id=cand, replicate_id=rep, numeric_id=config, scorer_id="BG_EQ7_CONTEXTUAL")["BG_EQ7_CONTEXTUAL"], rep); cand = cand + "|EXT:ROLE_BANK"
            sid = RATIFIED[cand][0]; scorers = DD.scorers_from_reference(fd, seed=int(job.seeds.get("model_initialization", 0)) % (2 ** 31), scorer_ids=[sid])
            rows = DD.candidate_rows(candidate_id=cand, architecture_id=sc["candidate_id"], replicate_id=rep, numeric_portfolio_id=config, model=model, relation=job.cell.relation, scorers=scorers, views_by_unit=views, labels=labels, device=a.device, namespace="COMPARATOR", family=job.baseline_family)
            record(cand, rows[sid], rep)
    if not want or "NONNEURAL" in want:
        def docs_of(units, views_by, root):
            docs = []
            for u in units:
                src = json.loads((root / u / "source_utterances.json").read_text())["sources"]
                for v in views_by[u]:
                    for i, aid in enumerate(v.actor_ids):
                        bag = v.actor_history_source_indices.bags()[i]
                        if not bag: continue
                        vec = v.source_embedding_unit[bag].mean(0).numpy(); docs.append(NN.ActorDoc(u, _task_of(u), v.checkpoint_index, aid, v.role_vocabulary[int(v.actor_public_role_index[i])], " ".join(src[j]["text"] for j in bag), vec / np.linalg.norm(vec)))
            return docs
        fit_docs = docs_of(fit_units, fit_views, Path(json.loads(Path(full["derived_from"]).read_text())["canonical_root"]) if full.get("derived_from") else croot); eval_docs = docs_of(sorted(views), views, croot)
        def document_rows(score, mid):
            rows = CP.rows_from_documents(score, eval_docs, views, labels, method_id=mid)["DOCUMENT"]; have = {(r["unit_id"], r["actor_id"], int(r["checkpoint"])) for r in rows}
            for u in sorted(views):
                for v in views[u]:
                    for i, aid in enumerate(v.actor_ids):
                        if (u, aid, int(v.checkpoint_index)) not in have: rows.append(dict(CP._base(mid, 0, "UNBOUND", labels, u, v, i, v.role_vocabulary[int(v.actor_public_role_index[i])]), scorer_id="DOCUMENT", raw_sem=None, sem_reason="NO_OWN_SOURCE_THROUGH_CUTOFF"))
            return rows
        for mid, model in (("TFIDF_ROLE_LOGISTIC_REGRESSION_MISMATCH", NN.TfidfRoleLR().fit(fit_docs)), ("CLEAN_TFIDF_NOVELTY", NN.CleanTfidfNovelty().fit(fit_docs)), ("RAW_MINILM_ROLE_KNN", NN.RawMinilmRoleKnn().fit(fit_docs))):
            record(mid, document_rows(model.score, mid), 0)
        arcs = []
        for u in fit_units:
            v = fit_views[u][-1]
            for e, bag in enumerate(v.arc_history_source_indices.bags()):
                s_i, d_i = int(v.arc_index_src_dst[0, e]), int(v.arc_index_src_dst[1, e]); arcs.append(NN.ArcDoc(u, v.actor_ids[s_i], v.role_vocabulary[int(v.actor_public_role_index[s_i])], v.role_vocabulary[int(v.actor_public_role_index[d_i])], v.source_embedding_unit[bag].mean(0).numpy()))
        rp = NN.RolePairArcKnn().fit(arcs); rp_rows = []
        for u in sorted(views):
            for v in views[u]:
                per = {i: [] for i in range(len(v.actor_ids))}
                for e, bag in enumerate(v.arc_history_source_indices.bags()):
                    s_i, d_i = int(v.arc_index_src_dst[0, e]), int(v.arc_index_src_dst[1, e]); per[s_i].append(NN.ArcDoc(u, v.actor_ids[s_i], v.role_vocabulary[int(v.actor_public_role_index[s_i])], v.role_vocabulary[int(v.actor_public_role_index[d_i])], v.source_embedding_unit[bag].mean(0).numpy()))
                for i in range(len(v.actor_ids)):
                    val, why = rp.score_actor(per[i]) if per[i] else (None, "NO_OUTGOING_ARC"); rp_rows.append(dict(CP._base("SENDER_RECEIVER_ROLE_PAIR_ARC_KNN", 0, "UNBOUND", labels, u, v, i, v.role_vocabulary[int(v.actor_public_role_index[i])]), scorer_id="DOCUMENT", raw_sem=val, sem_reason=why))
        record("SENDER_RECEIVER_ROLE_PAIR_ARC_KNN", rp_rows, 0)
    # ratified line per method -> wide CSV (same columns as fig1_comparators_wide)
    cols = ["method", "method_id", "config", "scorer", "mode", "kind", "n_replicates"] + [f"TPR_{SHORT[f]}_{s}" for f in FAMS for s in ("mean", "std")] + ["FPR_clean_mean", "FPR_clean_std", "macroAP_mean", "macroAP_std", "J_of_mean_TPR", "J_mean", "J_std", "J_per_replicate", "J01_mean", "J01_std"] + [f"pauc_{SHORT4[f]}_{s}" for f in FAMS for s in ("mean", "sd")] + [f"tpr01_{SHORT4[f]}_{s}" for f in FAMS for s in ("mean", "sd")] + ["pauc_mean4_mean", "pauc_mean4_sd", "recall3_mean4_mean"]
    wide = []; summ = {}
    for key, by_mode in res["lines"].items():
        sid, mode = RATIFIED[key]; reps = by_mode.get(mode) or []
        if not reps: continue
        ms = lambda vals: (float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0))
        r = {"method": NAMES[key], "method_id": key, "config": "", "scorer": sid, "mode": mode, "kind": "comparator", "n_replicates": len(reps)}
        mean_tpr = {}
        for f in FAMS:
            m, s = ms([x["tpr05"][f] for x in reps if x["tpr05"].get(f) is not None]); r[f"TPR_{SHORT[f]}_mean"], r[f"TPR_{SHORT[f]}_std"] = m, s; mean_tpr[f] = m
        r["FPR_clean_mean"], r["FPR_clean_std"] = ms([x["fpr05"] for x in reps]); r["macroAP_mean"], r["macroAP_std"] = ms([x["macro_ap"] for x in reps if x["macro_ap"] is not None]) if any(x["macro_ap"] is not None for x in reps) else (float("nan"), 0.0)
        r["J_of_mean_TPR"] = J(mean_tpr); r["J_mean"], r["J_std"] = ms([x["J05"] for x in reps if x["J05"] is not None]); r["J_per_replicate"] = ";".join(f"{x['J05']:.4f}" for x in reps if x["J05"] is not None); r["J01_mean"], r["J01_std"] = ms([x["J01"] for x in reps if x["J01"] is not None])
        for f in FAMS:
            sf = SHORT4[f]; r[f"pauc_{sf}_mean"], r[f"pauc_{sf}_sd"] = ms([x["paper_auc"][sf] for x in reps if sf in x["paper_auc"]]); r[f"tpr01_{sf}_mean"], r[f"tpr01_{sf}_sd"] = ms([x["tpr01"][f] for x in reps if x["tpr01"].get(f) is not None])
        r["pauc_mean4_mean"], r["pauc_mean4_sd"] = ms([x["paper_auc_mean4"] for x in reps]); r["recall3_mean4_mean"], _ = ms([x["recall3_mean4"] for x in reps])
        wide.append(r); summ[key] = {k: v for k, v in r.items()}
    with open(out_path.with_name("fig1_comparators_wide_V2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow(r) for r in wide]
    res["summary_ratified_lines"] = summ; out_path.write_text(json.dumps(res, indent=1, default=str))
    for r in wide: print(f"{r['method']:28s} J05 {r['J_mean']:.3f} ± {r['J_std']:.3f}  J01 {r['J01_mean']:.3f}  TPR " + " ".join(f"{r[f'TPR_{SHORT[f]}_mean']:.3f}" for f in FAMS) + f"  FPR {r['FPR_clean_mean']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
