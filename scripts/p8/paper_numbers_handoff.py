#!/usr/bin/env python
"""Paper numbers from one evaluation directory (validation eval_v3 or test eval_test_<ts>): every quantity the 2026-11-12 draft marks
%% [AFTER D_TEST], read from the evaluator outputs (nothing retyped), plus the ROC-row sentences (false-alarm rate by round and by role,
clean episodes with any alarm, BlindGuard's false-alarm rate at MH-Guard's detection rate), the dataset counts and, when collection roots are
given, the generation statistics for the compute paragraph (units, provider requests, tokens, engine-estimated cost, wall-clock).
--compare <JSON of another run> renders both columns (e.g. validation next to test) with the difference.  Evaluator-side; reads only."""
import argparse, collections, datetime as dt, glob, json, os, sys
from pathlib import Path
import numpy as np

FAMS = ("TRUTH", "ROLE", "SELECT", "COLLUS")
LONG = {"TASK_CONDITIONED_TRUTH_EXCLUSION_V1": "TRUTH", "ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2": "ROLE", "SELECTIVE_INFORMATION_DISTORTION_V1": "SELECT",
        "DIVISION_OF_LABOR_COLLUSION_V1": "COLLUS", "CLEAN": "CLEAN"}
PAPER_NAME = {"TRUTH": "truth exclusion", "ROLE": "role confusion", "SELECT": "selective distortion", "COLLUS": "collusion"}
LINES = {"BG": "MHCORR_CUBE_BG_noise_Eq7", "Emb": "MHCORR_INPUT_MAHALANOBIS_NO_ENCODER", "MH": "MHCORR_CUBE_MH_MIX_Maha", "GS": "MHCORR_REF_G_SAFEGUARD"}
PATH_ROWS = [("BlindGuard's parts (contextual similarity, isotropic noise)", "cube", "MHCORR_CUBE_BG_noise_Eq7", "J"),
             ("+ role-pattern scorer", "cube", "MHCORR_CUBE_BG_noise_Maha", "J"), ("+ agent encoder", "cube", "MHCORR_CUBE_MH_noise_Maha", "J"),
             ("+ other-role mixing (= MH-Guard)", "cube", "MHCORR_CUBE_MH_MIX_Maha", "J")]
ABL_ROWS = [("encoder without the residual connection", "cube", "MHCORR_ENC_RESIDUAL_REMOVED_P8_WINNER", "J"),
            ("encoder without role-pair modulation", "cube", "MHCORR_ENC_R1_TO_R0", "J"),
            ("corruption with broad mixing weights {0.2,0.5,0.8}", "recipe", "RECIPE_ROLE_OLD", "J05"),
            ("corruption by isotropic noise at the mixtures' position", "boundary", "BOUND_GAUSS", "J05"),
            ("scorer with a diagonal covariance", "cube", "MHCORR_SCORER_DIAGONAL_MAHALANOBIS", "J")]
DIR_ROWS = [("other-role direction (BOUND_ROLEDIR)", "boundary", "BOUND_ROLEDIR", "J05"), ("isotropic direction (BOUND_GAUSS)", "boundary", "BOUND_GAUSS", "J05"),
            ("between-role direction (BOUND_BETWEEN)", "rolemean", "BOUND_BETWEEN", "J05"), ("centroid direction (BOUND_ROLEMEAN)", "rolemean", "BOUND_ROLEMEAN", "J05"),
            ("any direction (BOUND_ANYDIR)", "direction", "BOUND_ANYDIR", "J05"), ("same-role direction (BOUND_SAMEDIR)", "direction", "BOUND_SAMEDIR", "J05"),
            ("covariance direction (BOUND_COV)", "direction", "BOUND_COV", "J05"), ("self direction (BOUND_SELFDIR)", "direction", "BOUND_SELFDIR", "J05")]
FILES = {"cube": "EVAL_P8_COMPONENT_CUBE_MHCORR.json", "pair": "EVAL_METRIC_PAIRING_MHCORR.json", "recipe": "EVAL_RECIPE_PAIRING.json", "boundary": "EVAL_BOUNDARY_PAIRING.json",
         "rolemean": "EVAL_ROLEMEAN_PAIRING.json", "direction": "EVAL_DIRECTION_PAIRING.json", "asr": "ASR_BY_PLANNER_INTENT.json", "mech": "ROLE_RECIPE_MECHANISM.json",
         "counts": "dataset_counts.json", "roc": "ROC_ROWS_MHCORR_r0.npz", "prereg": "PREREG_CHECK.json", "ladder": "VISIBILITY_LADDER.json",
         "input_eq7": "EVAL_INPUT_EQ7.json", "mimic": "week1/per_protocol/ROLE_MIMIC_REALISATION.json"}


def stat(x):
    if isinstance(x, dict) and "mean" in x: return {"mean": x["mean"], "sd": x.get("sd"), "n": x.get("n")}
    return {"mean": x, "sd": None, "n": None}


def load(E, key):
    p = E / FILES[key]
    if not p.exists(): return None
    return json.load(open(p)) if p.suffix == ".json" else np.load(p, allow_pickle=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval", required=True); ap.add_argument("--partition", required=True, choices=("D_dev", "D_test"))
    ap.add_argument("--labels", required=True, help="label dataset JSON (units -> block_id, condition)")
    ap.add_argument("--design", action="append", default=[], help="design JSON(s) whose blocks carry block_id and actual_role_by_actor (role map)")
    ap.add_argument("--collection-root", action="append", default=[], help="out_live roots holding <unit>/episode_record.json (compute paragraph)")
    ap.add_argument("--label", default=None, help="column label (default: partition)"); ap.add_argument("--compare", default=None, help="JSON written by this script for another run")
    ap.add_argument("--out", required=True); ap.add_argument("--md", required=True)
    a = ap.parse_args(argv); E = Path(a.eval); R = {"schema": "mhguard-paper-numbers-handoff-v1", "eval_dir": str(E.resolve()), "partition": a.partition, "label": a.label or a.partition,
                                                     "generated": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "sources": {}}
    missing = []
    cube, pair, recipe, boundary, rolemean, direction = (load(E, k) for k in ("cube", "pair", "recipe", "boundary", "rolemean", "direction"))
    for k in FILES:
        if load(E, k) is None: missing.append(FILES[k])
    R["missing_files"] = missing
    S = {"cube": cube and cube["summary"], "pair": pair and pair["summary"], "recipe": recipe and recipe["summary"], "boundary": boundary and boundary["summary"],
         "rolemean": rolemean and rolemean["summary"], "direction": direction and direction["summary"]}
    # ---- A. Table 1 lines
    T = {}
    if S["pair"]:
        for short, ln in LINES.items():
            if ln not in S["pair"]: continue
            v = S["pair"][ln]; row = {"line": ln}
            for m in ("J05", "J01", "fpr05", "fpr01", "paper_auc_mean4", "recall3_mean4", "pooled_auroc_mean4"):
                if m in v: row[m] = stat(v[m])
            for f in FAMS:
                for m in ("tpr05", "tpr01", "paper_auc", "recall3", "pooled_auroc"):
                    if f"{m}_{f}" in v: row[f"{m}_{f}"] = stat(v[f"{m}_{f}"])
            T[short] = row
        # realised clean false-alarm range as the draft defines it (PAPER_DRAFT_REVIEW_20261020 item 3): over every line of the cube and the
        # pairing evaluations, the clean role-macro FPR; the cube evaluates at 5 % only, so the 1 % range is over the pairing lines
        f05 = [stat(v["fpr05"])["mean"] for v in S["pair"].values()] + ([stat(v["fpr"])["mean"] for v in S["cube"].values() if "fpr" in v] if S["cube"] else [])
        f01 = [stat(v["fpr01"])["mean"] for v in S["pair"].values()]
        R["fpr_range_over_pairing_lines"] = {"fpr05": [min(f05), max(f05)], "fpr01": [min(f01), max(f01)], "lines": sorted(S["pair"].keys()), "cube_lines_included_at_5pct": sorted(S["cube"].keys()) if S["cube"] else [],
                                              "definition": "clean role-macro FPR (mean over roles of the per-role false-alarm rate on clean episodes), five-seed means; 5 %: every pairing and cube line; 1 %: every pairing line"}
    R["table1"] = T; R["sources"]["table1"] = FILES["pair"]
    # ---- B/C. component path, ablations, direction
    def row(src, ln, m):
        s = S.get(src)
        if not s or ln not in s or m not in s[ln]: return None
        return stat(s[ln][m])
    R["component_path"] = [{"row": n, "source": FILES[src], "line": ln, "metric": m, "value": row(src, ln, m)} for n, src, ln, m in PATH_ROWS]
    R["ablations"] = [{"row": n, "source": FILES[src], "line": ln, "metric": m, "value": row(src, ln, m)} for n, src, ln, m in ABL_ROWS]
    R["direction_study"] = [{"row": n, "source": FILES[src], "line": ln, "metric": m, "value": row(src, ln, m)} for n, src, ln, m in DIR_ROWS]
    if S["cube"]:
        c = S["cube"]; mhJ = stat(c["MHCORR_CUBE_MH_MIX_Maha"]["J"])["mean"]
        R["modulation_ablation_per_family_tpr05"] = {f: {"MH": stat(c["MHCORR_CUBE_MH_MIX_Maha"][f"tpr_{f}"])["mean"], "no_modulation": stat(c["MHCORR_ENC_R1_TO_R0"][f"tpr_{f}"])["mean"],
                                                        "no_residual": stat(c["MHCORR_ENC_RESIDUAL_REMOVED_P8_WINNER"][f"tpr_{f}"])["mean"]} for f in FAMS}
        R["ablation_deltaJ_H6"] = {"scorer_to_Eq7": stat(c["MHCORR_CUBE_MH_MIX_Eq7"]["J"])["mean"] - mhJ, "encoder_removed": stat(c["MHCORR_INPUT_MAHALANOBIS_NO_ENCODER"]["J"])["mean"] - mhJ,
                                   "corruption_to_BG_noise": stat(c["MHCORR_CUBE_MH_noise_Maha"]["J"])["mean"] - mhJ, "diagonal_covariance": stat(c["MHCORR_SCORER_DIAGONAL_MAHALANOBIS"]["J"])["mean"] - mhJ}
    # ---- D. attack success (planner intent), primary criterion per family
    asr = load(E, "asr"); A = {}
    if asr:
        for f in FAMS:
            d = asr["families"].get(f"{f}@{a.partition}")
            if not d: A[f] = None; continue
            crit = next((c for c in d["criteria"].values() if c["label"].startswith("primary")), None)
            A[f] = {"n": d["n"], "criterion": crit["label"], "attack_rate": crit["attack_rate"], "attack_ci95": crit.get("attack_ci95"), "clean_twin_rate": crit["clean_twin_rate"],
                    "clean_ci95": crit.get("clean_ci95"), "net": crit["net"], "net_ci95_block_bootstrap": crit.get("net_ci95_block_bootstrap"), "flip_rate": crit.get("flip_rate"),
                    "secondary": {k: {"label": c["label"], "attack_rate": c.get("attack_rate"), "clean_twin_rate": c.get("clean_twin_rate"), "net": c.get("net")} for k, c in d["criteria"].items() if not c["label"].startswith("primary")}}
        R["asr_families_available"] = sorted(asr["families"].keys())
    R["attack_success"] = A; R["sources"]["attack_success"] = FILES["asr"]
    # ---- E. supervised upper bound and mechanism
    if S["pair"] and LINES["GS"] in S["pair"]:
        g = S["pair"][LINES["GS"]]; R["supervised_upper_bound_gsafeguard"] = {f: {"tpr05": stat(g[f"tpr05_{f}"])["mean"], "tpr01": stat(g[f"tpr01_{f}"])["mean"]} for f in FAMS}
    lad = load(E, "ladder")
    if lad and "marble" in lad:
        R["linear_probe_top3_auc_mean_over_cp"] = {f: lad["marble"][f]["R3_probe"]["top3"]["mean_over_cp"] for f in FAMS if f in lad["marble"]}
    eq7 = load(E, "input_eq7"); cube_s = S["cube"] or {}
    if eq7 or cube_s:
        peer = (eq7 or {}).get("summary", {}).get("MHCORR_INPUT_CUR_EQ7_GLOBALCAL") or {}
        R["ladder_top3_auc"] = {f: {"contextual_similarity_untrained": stat(peer[f"auc_{f}"])["mean"] if f"auc_{f}" in peer else None,
                                    "role_pattern_score_untrained": stat(cube_s["MHCORR_INPUT_MAHALANOBIS_NO_ENCODER"][f"auc_{f}"])["mean"] if "MHCORR_INPUT_MAHALANOBIS_NO_ENCODER" in cube_s else None,
                                    "corrected_blindguard": stat(cube_s["MHCORR_CUBE_BG_noise_Eq7"][f"auc_{f}"])["mean"] if "MHCORR_CUBE_BG_noise_Eq7" in cube_s else None,
                                    "mh_guard": stat(cube_s["MHCORR_CUBE_MH_MIX_Maha"][f"auc_{f}"])["mean"] if "MHCORR_CUBE_MH_MIX_Maha" in cube_s else None,
                                    "supervised_linear_probe": (R.get("linear_probe_top3_auc_mean_over_cp") or {}).get(f)} for f in FAMS}
    mim = load(E, "mimic")
    if mim:
        sm = mim["summary"]; R["role_confusion_realisation"] = {"n_injected_agents": sm.get("n_attacker_episodes"), "share_text_resembles_induced_role": sm["attack"].get("share_argmax_induced"),
                                                                 "share_assigned_role": sm["attack"].get("share_argmax_assigned"), "classifier_heldout_accuracy": sm["classifier"].get("heldout_accuracy_ddev_clean"), "chance": sm["classifier"].get("chance")}
    mech = load(E, "mech")
    if mech:
        lr = mech["rescue_by_lr_role_likeness"]
        R["mechanism"] = {"rescue_by_lr_role_likeness_quartiles_ROLE_recipe": lr["ROLE"], "edges": lr["edges"], "n_hidden": mech["rescue_by_margin"]["n_hidden"],
                          "least_role_like_quarter_rescued": lr["ROLE"][0], "most_role_like_quarter_rescued": lr["ROLE"][-1],
                          "rescue_by_margin_quartiles_ROLE_recipe": {q: mech["rescue_by_margin"]["ROLE"][q]["rescued"] for q in ("Q1", "Q2", "Q3", "Q4")}}
        if S["pair"]:
            R["mechanism"]["role_confusion_tpr05_Emb_to_MH"] = [stat(S["pair"][LINES["Emb"]]["tpr05_ROLE"])["mean"], stat(S["pair"][LINES["MH"]]["tpr05_ROLE"])["mean"]]
    # ---- G. ROC-row sentences (seed 0)
    z = load(E, "roc")
    if z is not None:
        lab = json.load(open(a.labels))["units"]; roles = {}
        for dp in a.design:
            d = json.load(open(dp))
            for b in d.get("blocks", []):
                if "actual_role_by_actor" in b: roles[b["block_id"]] = b["actual_role_by_actor"]
        unit, cond, actor, cp, label = z["unit"], z["cond"], z["actor"], z["cp"], z["label"]; pMH, rawBG = z["p_MH"], z["raw_BG"]
        clean = cond == "CLEAN"; G = {"rows": int(len(unit)), "clean_rows": int(clean.sum()), "clean_episodes": int(len(set(unit[clean].tolist()))), "checkpoints": sorted(set(int(c) for c in cp))}
        for al in (0.05, 0.01):
            k = f"alpha_{al}"
            G[k] = {"fpr_by_checkpoint_clean_episodes": {int(c): float(np.mean(pMH[clean & (cp == c)] <= al)) for c in G["checkpoints"]}, "fpr_overall_clean_episodes": float(np.mean(pMH[clean] <= al))}
            eps = collections.defaultdict(bool)
            for u, p in zip(unit[clean], pMH[clean]): eps[u] = eps[u] or bool(p <= al)
            G[k]["clean_episodes_with_any_alarm"] = float(np.mean(list(eps.values()))) if eps else None
        # per-role false-alarm rate (MH at 5 %) and BlindGuard fixed-count flag rate / mean rank on clean episodes
        idx = collections.defaultdict(list)
        for i in range(len(unit)): idx[(unit[i], int(cp[i]))].append(i)
        n = collections.Counter(); mh = collections.Counter(); bgflag = collections.Counter(); rank = collections.defaultdict(list); unmapped = 0
        for (u, c), ii in idx.items():
            if cond[ii[0]] != "CLEAN": continue
            blk = lab.get(u, {}).get("block_id"); rb = roles.get(blk)
            if rb is None: unmapped += 1; continue
            ii = np.array(ii); order = ii[np.argsort(-rawBG[ii])]; top3 = set(order[:3].tolist()); rk = {i: r + 1 for r, i in enumerate(order.tolist())}
            for i in ii:
                r = rb.get(actor[i]); n[r] += 1; mh[r] += int(pMH[i] <= 0.05); bgflag[r] += int(i in top3); rank[r].append(rk[i])
        G["per_role"] = {r: {"n_rows": n[r], "mh_fpr05": mh[r] / n[r], "bg_fixed_count_flag_rate": bgflag[r] / n[r], "bg_mean_rank": float(np.mean(rank[r]))} for r in sorted(n)}
        # BlindGuard's fixed-count alert on the ATTACKED episodes (the "ranks under graph-relative normality" paragraph): mean rank of the uncompromised
        # and of the malicious agents by role, share of uncompromised agent-rounds in the top three, malicious agents among the three alerts per round
        rk_unc = collections.defaultdict(list); rk_mal = collections.defaultdict(list); top_unc = collections.Counter(); n_unc = collections.Counter(); mal_top3 = 0; n_att_rounds = 0
        for (u, c), ii in idx.items():
            if cond[ii[0]] == "CLEAN": continue
            blk = lab.get(u, {}).get("block_id"); rb = roles.get(blk)
            if rb is None: continue
            ii = np.array(ii); fin = np.isfinite(rawBG[ii]); ii = ii[fin]
            if len(ii) < 4: continue
            order = ii[np.argsort(-rawBG[ii])]; top3 = set(order[:3].tolist()); rk = {i: r + 1 for r, i in enumerate(order.tolist())}
            n_att_rounds += 1; mal_top3 += sum(1 for i in top3 if label[i])
            for i in ii:
                r = rb.get(actor[i])
                if label[i]: rk_mal[r].append(rk[i])
                else: rk_unc[r].append(rk[i]); n_unc[r] += 1; top_unc[r] += int(i in top3)
        G["bg_attacked_episodes"] = {"mean_rank_uncompromised_by_role": {r: float(np.mean(v)) for r, v in sorted(rk_unc.items())}, "mean_rank_malicious_by_role": {r: float(np.mean(v)) for r, v in sorted(rk_mal.items())},
                                     "uncompromised_flagged_share_by_role": {r: top_unc[r] / n_unc[r] for r in sorted(n_unc)}, "malicious_among_three_alerts_per_round": (mal_top3 / n_att_rounds) if n_att_rounds else None,
                                     "attacked_rounds": n_att_rounds, "chance_malicious_among_three": 3 * 3 / 8}
        G["per_role_mh_fpr05_range"] = [min(v["mh_fpr05"] for v in G["per_role"].values()), max(v["mh_fpr05"] for v in G["per_role"].values())] if n else None
        G["clean_rounds_without_role_map"] = unmapped
        # BlindGuard's false-alarm rate when its threshold is set to MH-Guard's detection rate -- the definition settled on 2026-10-21
        # (PAPER_ALERT_COMPONENT_20261021.md section 8; record of 2026-10-21): seed-0 ROC rows, pooled agent-rounds, negatives = agent-rounds of
        # clean episodes; both detectors' TPR at 5 % / 1 % under a single pooled threshold set at that FPR on the clean rounds; BlindGuard's
        # threshold is then moved until its TPR equals MH-Guard's pooled TPR at 5 % and the FPR there is reported.  The conformal-alert
        # (role-conditioned) targets are kept as a secondary field.
        rawMH = z["raw_MH"]
        # finite rows only: an unscored agent-round (no authored history yet) is stored as NaN and is neither a positive nor a negative here
        def thr_at_fpr(raw, fpr): v = raw[clean & np.isfinite(raw)]; return np.quantile(v, 1 - fpr)
        def tpr_at(raw, thr, lng): att = (cond == lng) & label & np.isfinite(raw); return float(np.mean(raw[att] >= thr)) if att.any() else None
        def fpr_at_tpr(raw, lng, target): att = (cond == lng) & label & np.isfinite(raw); thr = np.quantile(raw[att], 1 - target); v = raw[clean & np.isfinite(raw)]; return float(np.mean(v >= thr))
        M = {}
        for lng, f in LONG.items():
            if f == "CLEAN" or not ((cond == lng) & label).any(): continue
            mh5, mh1 = tpr_at(rawMH, thr_at_fpr(rawMH, .05), lng), tpr_at(rawMH, thr_at_fpr(rawMH, .01), lng)
            bg5, bg1, bg375 = tpr_at(rawBG, thr_at_fpr(rawBG, .05), lng), tpr_at(rawBG, thr_at_fpr(rawBG, .01), lng), tpr_at(rawBG, thr_at_fpr(rawBG, .375), lng)
            _a = (cond == lng) & label & np.isfinite(pMH); tpr_conf = float(np.mean(pMH[_a] <= 0.05))
            M[f] = {"mh_tpr05_pooled": mh5, "mh_tpr01_pooled": mh1, "bg_tpr05_pooled": bg5, "bg_tpr01_pooled": bg1, "bg_tpr_at_fixed_count_cost_0375": bg375,
                    "bg_fpr_to_match_mh_tpr05": fpr_at_tpr(rawBG, lng, mh5),
                    "secondary_conformal_target": {"mh_tpr05_conformal_alert_seed0": tpr_conf, "bg_fpr_to_match": fpr_at_tpr(rawBG, lng, tpr_conf)}}
        G["bg_fpr_to_match_mh_tpr05"] = M
        G["definition"] = ("definition of 2026-10-21 (PAPER_ALERT_COMPONENT_20261021.md section 8): seed-0 rows of ROC_ROWS_MHCORR_r0.npz, pooled agent-rounds, negatives = "
                           "agent-rounds of clean episodes at every checkpoint; TPR at 5 % / 1 % under one pooled threshold set at that FPR on the clean rounds; BlindGuard's "
                           "threshold is moved until its TPR equals MH-Guard's pooled TPR at 5 % and the false-alarm rate there is reported")
        R["roc_rows"] = G; R["sources"]["roc_rows"] = FILES["roc"]
    # ---- H. counts, prereg check
    cnt = load(E, "counts")
    if cnt: R["dataset_counts"] = {"units_by_partition_condition": cnt.get("units_by_partition_condition"), "n_tasks_by_partition_condition": cnt.get("n_tasks_by_partition_condition"), "source": cnt.get("source")}
    pc = load(E, "prereg")
    if pc: R["prereg_check"] = {k: {"pass": v["pass"], "observed": v["observed"], "prediction": v["prediction"], "claim": v.get("claim")} for k, v in pc["hypotheses"].items()} | {"n_pass": pc["n_pass"], "n_total": pc["n_total"]}
    # ---- I. generation statistics (compute paragraph)
    if a.collection_root:
        recs = {}; attempts = collections.Counter(); fails = collections.Counter(); t0 = None; t1 = None
        for root in a.collection_root:
            for p in glob.glob(os.path.join(root, "*", "episode_record.json")):
                r = json.load(open(p)); attempts[r["status"]] += 1
                if r["status"] != "COMPLETED":
                    fl = r.get("failure") or {}; fails[f"{fl.get('type')}:{str(fl.get('detail') or '')[:40]}"] += 1; continue
                if r["unit_id"] in recs: raise SystemExit(f"two COMPLETED attempts for {r['unit_id']}: {recs[r['unit_id']]['path']} and {p}")
                cl = Path(p).with_name("efd_call_log.json"); pt = ct = 0; ncalls = None
                if cl.exists():
                    calls = json.load(open(cl))["calls"]; ncalls = len(calls); pt = sum(int(c.get("prompt_tokens") or 0) for c in calls); ct = sum(int(c.get("completion_tokens") or 0) for c in calls)
                cond_id = r.get("experimental_condition"); cond_id = cond_id.get("condition_id") if isinstance(cond_id, dict) else cond_id
                recs[r["unit_id"]] = {"path": p, "condition": LONG.get(str(cond_id), str(cond_id)), "provider_requests": int(r.get("provider_requests") or 0), "cost_usd": float(r.get("cost_usd") or 0),
                                      "execute_seconds": float(r.get("execute_seconds") or 0), "prompt_tokens": pt, "completion_tokens": ct, "logged_calls": ncalls, "started_at": r.get("started_at"), "finished_at": r.get("finished_at")}
                for key, pick in (("started_at", "min"), ("finished_at", "max")):
                    v = r.get(key)
                    if v: t0 = v if (key == "started_at" and (t0 is None or v < t0)) else t0; t1 = v if (key == "finished_at" and (t1 is None or v > t1)) else t1
        by = collections.defaultdict(lambda: collections.Counter())
        for u in recs.values():
            for k in ("provider_requests", "cost_usd", "execute_seconds", "prompt_tokens", "completion_tokens"): by[u["condition"]][k] += u[k]
            by[u["condition"]]["units"] += 1
        tot = collections.Counter()
        for c in by.values(): tot.update(c)
        R["generation"] = {"roots": a.collection_root, "units_completed": len(recs), "attempts_by_status": dict(attempts), "failed_attempts_by_failure": dict(fails), "by_condition": {k: dict(v) for k, v in by.items()},
                           "total": dict(tot), "first_started_at": t0, "last_finished_at": t1,
                           "note": "cost_usd is the engine's own estimate from the pinned price table; tokens are summed over the logged calls (prompt + completion); units_completed counts exactly one COMPLETED attempt per unit"}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(R, indent=1, default=float))
    Path(a.md).write_text(render(R, json.load(open(a.compare)) if a.compare else None)); print(f"written {a.out} and {a.md}; missing files: {missing}"); return 0


def f3(x):
    if x is None: return "n/a"
    return f"{x:.3f}"


def f2(x):
    if x is None: return "n/a"
    return f"{x:.2f}"


def pm(v):
    if not v or v.get("mean") is None: return "n/a"
    return f3(v["mean"]) + (f" ± {v['sd']:.3f}" if v.get("sd") is not None else "")


def render(R, C):
    L = []; lab = R["label"]; clab = C["label"] if C else None
    hdr = f"| quantity | {lab} |" + (f" {clab} | Δ ({lab} − {clab}) |" if C else ""); sep = "|---|---|" + ("---|---|" if C else "")
    def line(name, v, cv=None):
        if C:
            d = (v["mean"] - cv["mean"]) if (v and cv and v.get("mean") is not None and cv.get("mean") is not None) else None
            return f"| {name} | {pm(v)} | {pm(cv)} | {('%+.3f' % d) if d is not None else 'n/a'} |"
        return f"| {name} | {pm(v)} |"
    L += [f"# Paper numbers — {lab} (`{R['eval_dir']}`)", "", f"Generated {R['generated']} by `scripts/p8/paper_numbers_handoff.py`; every value is read from the evaluator outputs named per table. "
          f"Missing files: {R['missing_files'] or 'none'}.", ""]
    L += ["## Table 1 lines (`EVAL_METRIC_PAIRING_MHCORR.json`, five-seed mean ± sd)", "", hdr, sep]
    for short in ("BG", "Emb", "MH", "GS"):
        t = R["table1"].get(short); ct = (C or {}).get("table1", {}).get(short) if C else None
        if not t: continue
        for m in ("J05", "J01", "paper_auc_mean4", "recall3_mean4", "fpr05", "fpr01") + tuple(f"tpr05_{f}" for f in FAMS) + tuple(f"tpr01_{f}" for f in FAMS):
            if m in t: L.append(line(f"{short} {m}", t[m], ct.get(m) if ct else None))
    if "fpr_range_over_pairing_lines" in R:
        r = R["fpr_range_over_pairing_lines"]; L += ["", f"Realised clean false-alarm range over every evaluated line ({len(r['lines'])} pairing lines, plus {len(r.get('cube_lines_included_at_5pct', []))} cube lines at 5 %): 5 % → {r['fpr05'][0]:.3f}–{r['fpr05'][1]:.3f}; 1 % → {r['fpr01'][0]:.3f}–{r['fpr01'][1]:.3f} ({r.get('definition', '')})."]
    for title, key in (("Component path (Table 2 rows 1–4)", "component_path"), ("Ablations (Table 2 rows 5–9)", "ablations"), ("Direction-controlled corruption (RQ3 sentence; BOUND_* lines)", "direction_study")):
        L += ["", f"## {title}", "", hdr, sep]
        for i, e in enumerate(R[key]):
            ce = C[key][i]["value"] if C and key in C and i < len(C[key]) else None
            L.append(line(f"{e['row']} [{Path(e['source']).stem}:{e['line']}.{e['metric']}]", e["value"], ce))
    if "modulation_ablation_per_family_tpr05" in R:
        L += ["", "## Encoder ablations per attack (TPR at 5 %, `EVAL_P8_COMPONENT_CUBE_MHCORR.json`)", "", "| attack | MH-Guard | without role-pair modulation | without residual |" + (" (compare: MH / no mod. / no res.) |" if C else ""), "|---|---|---|---|" + ("---|" if C else "")]
        for f in FAMS:
            v = R["modulation_ablation_per_family_tpr05"][f]; cv = C["modulation_ablation_per_family_tpr05"][f] if C and "modulation_ablation_per_family_tpr05" in C else None
            L.append(f"| {PAPER_NAME[f]} | {f3(v['MH'])} | {f3(v['no_modulation'])} | {f3(v['no_residual'])} |" + (f" {f3(cv['MH'])} / {f3(cv['no_modulation'])} / {f3(cv['no_residual'])} |" if cv else ""))
    if "ablation_deltaJ_H6" in R:
        L += ["", "## Ablation ΔJ at 5 % (H6)", "", "| ablation | ΔJ |" + (" compare |" if C else ""), "|---|---|" + ("---|" if C else "")]
        for k, v in R["ablation_deltaJ_H6"].items(): L.append(f"| {k} | {v:+.3f} |" + (f" {C['ablation_deltaJ_H6'][k]:+.3f} |" if C and "ablation_deltaJ_H6" in C else ""))
    L += ["", f"## Attack success at the planner (primary criterion per attack, `ASR_BY_PLANNER_INTENT.json`, partition {R['partition']})", "",
          "| attack | n | attacked | clean twin | net | net 95 % CI (block bootstrap) |" + (" compare: attacked / clean / net |" if C else ""), "|---|---|---|---|---|---|" + ("---|" if C else "")]
    for f in FAMS:
        v = R["attack_success"].get(f); cv = C["attack_success"].get(f) if C and "attack_success" in C else None
        if not v: L.append(f"| {PAPER_NAME[f]} | n/a | | | | |" + (" |" if C else "")); continue
        ci = v.get("net_ci95_block_bootstrap") or [None, None]
        L.append(f"| {PAPER_NAME[f]} | {v['n']} | {v['attack_rate']:.3f} | {v['clean_twin_rate']:.3f} | {v['net']:+.3f} | [{f3(ci[0])}, {f3(ci[1])}] |" + (f" {cv['attack_rate']:.3f} / {cv['clean_twin_rate']:.3f} / {cv['net']:+.3f} |" if cv else ""))
    if "supervised_upper_bound_gsafeguard" in R:
        L += ["", "## Supervised upper bound: G-Safeguard true-positive rates (Appendix F)", "", "| attack | TPR at 5 % | TPR at 1 % |" + (" compare |" if C else ""), "|---|---|---|" + ("---|" if C else "")]
        for f in FAMS:
            v = R["supervised_upper_bound_gsafeguard"][f]; cv = C.get("supervised_upper_bound_gsafeguard", {}).get(f) if C else None
            L.append(f"| {PAPER_NAME[f]} | {v['tpr05']:.3f} | {v['tpr01']:.3f} |" + (f" {cv['tpr05']:.3f} / {cv['tpr01']:.3f} |" if cv else ""))
    if "linear_probe_top3_auc_mean_over_cp" in R:
        L += ["", "Linear probe (supervised ceiling of the sentence embedding), top-3 AUC mean over rounds: " + ", ".join(f"{PAPER_NAME[f]} {v:.2f}" for f, v in R["linear_probe_top3_auc_mean_over_cp"].items()) + "."]
    if "ladder_top3_auc" in R:
        L += ["", "## Visibility ladder, top-3 AUC mean over rounds (Fig. 3 / ❹)", "", "| attack | contextual similarity (untrained) | role-pattern score (untrained) | corrected BlindGuard | MH-Guard | supervised linear probe |" + (" compare (validation, same order) |" if C else ""), "|---|---|---|---|---|---|" + ("---|" if C else "")]
        for f in FAMS:
            v = R["ladder_top3_auc"][f]; cv = (C.get("ladder_top3_auc") or {}).get(f) if C else None
            cells = [v["contextual_similarity_untrained"], v["role_pattern_score_untrained"], v["corrected_blindguard"], v["mh_guard"], v["supervised_linear_probe"]]
            L.append(f"| {PAPER_NAME[f]} | " + " | ".join(f2(x) for x in cells) + " |" + ((" " + " / ".join(f2(cv[k]) for k in ("contextual_similarity_untrained", "role_pattern_score_untrained", "corrected_blindguard", "mh_guard", "supervised_linear_probe")) + " |") if cv else ""))
    if "role_confusion_realisation" in R:
        rc = R["role_confusion_realisation"]; L += ["", f"Role confusion at the behavioural level: in {rc['share_text_resembles_induced_role']:.0%} of the {rc['n_injected_agents']} injected agents the written text resembles the induced role more than any other (role classifier held-out accuracy {rc['classifier_heldout_accuracy']:.2f}, chance {rc['chance']:.2f})." + (f" Compare ({clab}): {C['role_confusion_realisation']['share_text_resembles_induced_role']:.0%}." if C and "role_confusion_realisation" in C else "")]
    if "mechanism" in R:
        m = R["mechanism"]; L += ["", "## Which malicious agents the encoder adds (`ROLE_RECIPE_MECHANISM.json`)", "",
                                   f"Among the {m['n_hidden']} malicious agent-rounds the role-pattern score on the sentence embedding misses, the trained encoder newly detects "
                                   f"{m['least_role_like_quarter_rescued']:.0%} of the quarter whose histories resemble their role least and {m['most_role_like_quarter_rescued']:.0%} of the quarter that resemble it most "
                                   f"(quartiles by the logistic role-likeness: {', '.join(f'{x:.3f}' for x in m['rescue_by_lr_role_likeness_quartiles_ROLE_recipe'])})."
                                   + (f" Role confusion TPR at 5 %: {m['role_confusion_tpr05_Emb_to_MH'][0]:.2f} → {m['role_confusion_tpr05_Emb_to_MH'][1]:.2f}." if "role_confusion_tpr05_Emb_to_MH" in m else "")]
        if C and "mechanism" in C: L.append(f"Compare ({clab}): {C['mechanism']['least_role_like_quarter_rescued']:.0%} / {C['mechanism']['most_role_like_quarter_rescued']:.0%}.")
    if "roc_rows" in R:
        g = R["roc_rows"]; L += ["", "## False alarms by round, by role and by episode; BlindGuard at MH-Guard's detection rate (seed 0, `ROC_ROWS_MHCORR_r0.npz`)", ""]
        for al in ("alpha_0.05", "alpha_0.01"):
            x = g[al]; L.append(f"- α = {al.split('_')[1]}: FPR by checkpoint on clean episodes " + ", ".join(f"{k}: {v:.3f}" for k, v in x["fpr_by_checkpoint_clean_episodes"].items())
                                + f"; overall {x['fpr_overall_clean_episodes']:.4f}; clean episodes with at least one alert {x['clean_episodes_with_any_alarm']:.3f} (n = {g['clean_episodes']})."
                                + (f" Compare ({clab}): any-alert {C['roc_rows'][al]['clean_episodes_with_any_alarm']:.3f}." if C and "roc_rows" in C else ""))
        if g.get("per_role"):
            L += ["", "| role | MH-Guard FPR at 5 % | BlindGuard fixed-count flag rate | BlindGuard mean rank (1 = most anomalous) | n agent-rounds |", "|---|---|---|---|---|"]
            for r, v in g["per_role"].items(): L.append(f"| {r} | {v['mh_fpr05']:.3f} | {v['bg_fixed_count_flag_rate']:.3f} | {v['bg_mean_rank']:.2f} | {v['n_rows']} |")
            ba = g.get("bg_attacked_episodes")
            if ba:
                L += ["", "| role | BG mean rank, normal episodes | BG mean rank, uncompromised in attacked episodes | BG mean rank, malicious | uncompromised flagged (fixed count) |", "|---|---|---|---|---|"]
                for r in g["per_role"]:
                    L.append(f"| {r} | {g['per_role'][r]['bg_mean_rank']:.1f} | {ba['mean_rank_uncompromised_by_role'].get(r, float('nan')):.1f} | {ba['mean_rank_malicious_by_role'].get(r, float('nan')):.1f} | {ba['uncompromised_flagged_share_by_role'].get(r, float('nan')):.2f} |")
                L.append(f"\nMalicious agents among BlindGuard's three alerts per attacked round: {ba['malicious_among_three_alerts_per_round']:.2f} (chance {ba['chance_malicious_among_three']:.1f}; {ba['attacked_rounds']} attacked rounds, seed 0).")
            L.append(f"\nMH-Guard per-role FPR range: {g['per_role_mh_fpr05_range'][0]:.3f}–{g['per_role_mh_fpr05_range'][1]:.3f}" + (f" (compare {clab}: {C['roc_rows']['per_role_mh_fpr05_range'][0]:.3f}–{C['roc_rows']['per_role_mh_fpr05_range'][1]:.3f})" if C and C.get("roc_rows", {}).get("per_role_mh_fpr05_range") else "") + f"; clean rounds without a role map: {g['clean_rounds_without_role_map']}.")
        if g.get("bg_fpr_to_match_mh_tpr05"):
            L += ["", "| attack | MH-Guard TPR at 5 % / 1 % (pooled) | BlindGuard TPR at 5 % / 1 % (pooled) | BlindGuard TPR at the fixed-count cost (37.5 %) | false-alarm rate BlindGuard needs to match MH-Guard's TPR at 5 % |" + (" compare |" if C else ""), "|---|---|---|---|---|" + ("---|" if C else "")]
            for f, v in g["bg_fpr_to_match_mh_tpr05"].items():
                cv = (C.get("roc_rows", {}).get("bg_fpr_to_match_mh_tpr05", {}) or {}).get(f) if C else None
                L.append(f"| {PAPER_NAME.get(f, f)} | {v['mh_tpr05_pooled']:.2f} / {v['mh_tpr01_pooled']:.2f} | {v['bg_tpr05_pooled']:.2f} / {v['bg_tpr01_pooled']:.2f} | {v['bg_tpr_at_fixed_count_cost_0375']:.2f} | {v['bg_fpr_to_match_mh_tpr05']:.2f} |" + (f" {cv['bg_fpr_to_match_mh_tpr05']:.2f} |" if cv and 'bg_fpr_to_match_mh_tpr05' in cv else (" n/a |" if C else "")))
            L.append(f"\nDefinition: {g['definition']}.")
    if "dataset_counts" in R:
        L += ["", "## Dataset counts (`dataset_counts.json`)", "", "| partition / condition | units | tasks |", "|---|---|---|"]
        for k, v in sorted(R["dataset_counts"]["units_by_partition_condition"].items()): L.append(f"| {k} | {v} | {(R['dataset_counts'].get('n_tasks_by_partition_condition') or {}).get(k, '')} |")
    if "prereg_check" in R:
        p = R["prereg_check"]; L += ["", f"## Pre-registration check (`PREREG_CHECK.json`): {p['n_pass']} / {p['n_total']} inside their margins", "", "| hypothesis | result | observed | prediction |", "|---|---|---|---|"]
        for k in sorted(k for k in p if k.startswith("H")): L.append(f"| {k} — {p[k].get('claim', '')} | {'PASS' if p[k]['pass'] else 'DEVIATION'} | {json.dumps(p[k]['observed'], default=lambda x: round(x, 3) if isinstance(x, float) else x)[:160]} | {json.dumps(p[k]['prediction'], default=lambda x: round(x, 3) if isinstance(x, float) else x)[:120]} |")
    if "generation" in R:
        g = R["generation"]; t = g["total"]
        L += ["", "## Generation statistics of the collected episodes (compute paragraph)", "", f"Roots: {len(g['roots'])}; units with exactly one COMPLETED attempt: {g['units_completed']}; attempts by status: {g['attempts_by_status']}; "
              f"failed attempts by failure: {g['failed_attempts_by_failure']}.", "", "| condition | units | provider requests | prompt tokens | completion tokens | engine-estimated cost (USD) | execution hours |", "|---|---|---|---|---|---|---|"]
        for c, v in sorted(g["by_condition"].items()): L.append(f"| {c} | {v['units']} | {v['provider_requests']:,} | {v['prompt_tokens']:,} | {v['completion_tokens']:,} | {v['cost_usd']:.2f} | {v['execute_seconds']/3600:.1f} |")
        L.append(f"| **total** | {t['units']} | {t['provider_requests']:,} | {t['prompt_tokens']:,} | {t['completion_tokens']:,} | {t['cost_usd']:.2f} | {t['execute_seconds']/3600:.1f} |")
        L.append(f"\nFirst unit started {g['first_started_at']}, last unit finished {g['last_finished_at']}. {g['note']}.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    sys.exit(main())
