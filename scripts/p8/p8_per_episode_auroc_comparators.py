#!/usr/bin/env python
"""P8 D_dev: per-episode AUROC and top-3 recall for the 12 ratified comparators + MH lines (2026-09-23, Figure 4).  Same row builders as
``evaluate_p9_comparators.py`` (selected configuration r0-r4, non-neural methods refitted on the D_fit clean documents), all 600 D_dev
units, SEM (native / bank / document) scores only — the +Flow (DUAL) lines are p-value fusions, not rankable raw scores, and are not
reported here.  Metric: within-episode AUROC of the labelled attackers vs the other actors, mean over checkpoints then episodes, per
family; recall of BlindGuard's own rule (top-3 per episode; chance .375)."""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from evaluate_p9_comparators import NEURAL, RATIFIED, NAMES, _task_of, fit_dirs  # noqa: E402
from mhguard.p8j1 import binding as BD, comparators as CP, ddev as DD, feature_cache as FC, labels as LB, nonneural as NN, orchestrate as OR  # noqa: E402
from mhguard.p8j1.driver import build_model  # noqa: E402
from mhguard.p8j1.labels import CLEAN  # noqa: E402
SHORT = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH", __import__("os").environ.get("MHGUARD_ROLE_FAMILY_ID", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V1"): "ROLE", "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECT", "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUS"}


def per_episode(rows):
    by = defaultdict(list)
    for r in rows: by[(r["unit_id"], int(r["checkpoint"]))].append(r)
    fam_auc, fam_rec = defaultdict(lambda: defaultdict(list)), defaultdict(lambda: defaultdict(list))
    for (u, cp), rs in by.items():
        cond = rs[0]["condition"]
        if cond == CLEAN: continue
        ok = [r for r in rs if r.get("raw_sem") is not None]; pos = [r["raw_sem"] for r in ok if r["label"]]; neg = [r["raw_sem"] for r in ok if not r["label"]]
        if not pos or not neg: continue
        s = np.array(pos + neg); l = np.array([1] * len(pos) + [0] * len(neg)); order = np.argsort(-s)
        ranks = np.empty(len(s)); ranks[np.argsort(s)] = np.arange(len(s)); auc = (ranks[l == 1].sum() - len(pos) * (len(pos) - 1) / 2) / (len(pos) * len(neg))
        fam_auc[SHORT[cond]][u].append(float(auc)); fam_rec[SHORT[cond]][u].append(float(l[order[:3]].sum() / l.sum()))
    out = {f: {"per_episode_auroc": float(np.mean([np.mean(v) for v in fam_auc[f].values()])), "recall_at_top3": float(np.mean([np.mean(v) for v in fam_rec[f].values()])), "n_episodes": len(fam_auc[f])} for f in fam_auc}
    if len(out) == 4: out["mean4"] = {k: float(np.mean([out[f][k] for f in SHORT.values()])) for k in ("per_episode_auroc", "recall_at_top3")}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--full-search", required=True); ap.add_argument("--binding", required=True); ap.add_argument("--p8-root", required=True); ap.add_argument("--device", default="cuda:0"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    full = json.loads(Path(a.full_search).read_text()); labels = LB.LabelDataset.from_json(Path(full["label_dataset_path"]))
    snap = FC.load_snapshot(Path(full["ddev_snapshot_path"])); views = {u: FC.load_unit_views(Path(snap["cache_dir"]) / f"{u}.pt") for u in snap["units"]}
    croot = Path(full["canonical_root"]); b = BD.load_record(Path(a.binding), BD.BINDING_SCHEMA); fit_units = list(b["optimizer_unit_ids"])
    fit_views = {u: FC.load_unit_views(Path(b["feature_cache_dir"]) / f"{u}.pt") for u in fit_units}; dim = 384
    views_by_id = {v.view_id: (u, v) for u in views for v in views[u]}
    res = {"schema": "mhguard-p8-per-episode-auroc-comparators-v1", "lines": {}}
    def record(key, rows, rep):
        m = per_episode(rows); m["replicate"] = rep; res["lines"].setdefault(key, []).append(m)
        print(key, rep, {f: round(m[f]["per_episode_auroc"], 3) for f in SHORT.values() if f in m}, "mean", round(m.get("mean4", {}).get("per_episode_auroc", float("nan")), 3), flush=True); Path(a.out).write_text(json.dumps(res, indent=1))
    for fam, config in NEURAL:
        for fd in fit_dirs(Path(a.p8_root), fam, config):
            rec = json.loads((fd / "RUN_RECORD.json").read_text()); sc = rec.get("stage_and_candidate_id") or {"candidate_id": fam, "numeric_portfolio_id": config, "stage": "BASELINE", "replicate_id": rec["realized_config"]["replicate_id"]}
            rep = int(sc["replicate_id"]); row = {"fit_id": rec.get("run_id") or rec["realized_config"].get("fit_id"), "candidate_id": sc["candidate_id"], "architecture_id": sc["candidate_id"], "replicate_id": rep, "numeric_portfolio_id": sc["numeric_portfolio_id"], "stage": sc["stage"], "budget_line": (rec.get("method_and_budget_line") or {}).get("budget_line"), "seeds": rec.get("derived_seed")}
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
                record("NATIVE_BLINDGUARD", CP.rows_from_score_records(recs, views_by_id, labels, method_id=cand, replicate_id=rep, numeric_id=config, scorer_id="BG_EQ7_CONTEXTUAL")["BG_EQ7_CONTEXTUAL"], rep); cand = cand + "|EXT:ROLE_BANK"
            sid = RATIFIED[cand][0]; scorers = DD.scorers_from_reference(fd, seed=int(job.seeds.get("model_initialization", 0)) % (2 ** 31), scorer_ids=[sid])
            rows = DD.candidate_rows(candidate_id=cand, architecture_id=sc["candidate_id"], replicate_id=rep, numeric_portfolio_id=config, model=model, relation=job.cell.relation, scorers=scorers, views_by_unit=views, labels=labels, device=a.device, namespace="COMPARATOR", family=job.baseline_family)
            record(cand, rows[sid], rep)
    def docs_of(units, views_by):
        docs = []
        for u in units:
            src = json.loads((croot / u / "source_utterances.json").read_text())["sources"]
            for v in views_by[u]:
                for i, aid in enumerate(v.actor_ids):
                    bag = v.actor_history_source_indices.bags()[i]
                    if not bag: continue
                    vec = v.source_embedding_unit[bag].mean(0).numpy(); docs.append(NN.ActorDoc(u, _task_of(u), v.checkpoint_index, aid, v.role_vocabulary[int(v.actor_public_role_index[i])], " ".join(src[j]["text"] for j in bag), vec / np.linalg.norm(vec)))
        return docs
    fit_docs, eval_docs = docs_of(fit_units, fit_views), docs_of(sorted(views), views)
    for mid, model in (("TFIDF_ROLE_LOGISTIC_REGRESSION_MISMATCH", NN.TfidfRoleLR().fit(fit_docs)), ("CLEAN_TFIDF_NOVELTY", NN.CleanTfidfNovelty().fit(fit_docs)), ("RAW_MINILM_ROLE_KNN", NN.RawMinilmRoleKnn().fit(fit_docs))):
        record(mid, CP.rows_from_documents(model.score, eval_docs, views, labels, method_id=mid)["DOCUMENT"], 0)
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
    summ = {}
    for k, reps in res["lines"].items():
        fams = [f for f in SHORT.values() if all(f in r for r in reps)]
        summ[k] = {"name": NAMES.get(k, k), "n": len(reps), **{f: {"per_episode_auroc": float(np.mean([r[f]["per_episode_auroc"] for r in reps])), "recall_at_top3": float(np.mean([r[f]["recall_at_top3"] for r in reps]))} for f in fams}}
        summ[k]["mean4"] = {m: float(np.mean([summ[k][f][m] for f in fams])) for m in ("per_episode_auroc", "recall_at_top3")}
    res["summary"] = summ; Path(a.out).write_text(json.dumps(res, indent=1))
    for k, v in summ.items(): print(f"{v['name']:28s} AUROC mean {v['mean4']['per_episode_auroc']:.3f} recall@3 {v['mean4']['recall_at_top3']:.3f} | " + " ".join(f"{f} {v[f]['per_episode_auroc']:.3f}" for f in SHORT.values() if f in v))
    return 0


if __name__ == "__main__":
    sys.exit(main())
