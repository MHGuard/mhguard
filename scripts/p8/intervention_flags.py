#!/usr/bin/env python
# Paper map (MH-Guard): Section 4.5 / Appendix F -- the alerts of the frozen fit used by the relaunch study.
"""Detect-then-relaunch intervention (user decision 2026-10-19, policy A): the online alarms of the frozen detector, read off the
recorded episodes.  MH-Guard is causal — the score of an actor at checkpoint c uses only the messages delivered up to c — so the
per-checkpoint p-values the validation evaluator computes on the recorded trace ARE the alarms an online deployment of the same
frozen fit and thresholds would have raised at that round.  This script writes, per episode, the alarm set at every checkpoint and the
cumulative alarm set ("flagged by c"), at alert levels .05 and .01, for one frozen fit (seed 0 = the deployed detector).
Thresholds: the validation protocol's 5 x 3 OOF fold map (clean rows of the other tasks calibrate the conformal p of each task), i.e.
exactly the thresholds behind the reported validation numbers; for the sealed test set the same script will take a fixed calibration
pool.  Evaluator-side; no training; no provider call; labels are read only to annotate which flagged actors were attackers."""
from __future__ import annotations
import argparse, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "scripts" / "p8"))
from week1_common import Validation, load_encoder, SHORT  # noqa: E402
from p8_component_cube_eval import rows_for  # noqa: E402
from p8_metric_pairing_eval import oof_pvalues  # noqa: E402
from mhguard.p8j1.labels import CLEAN  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full-search", required=True); ap.add_argument("--fit-dir", required=True); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--alphas", nargs="*", type=float, default=[0.05, 0.01]); ap.add_argument("--out", required=True); a = ap.parse_args(argv)
    t0 = time.time(); V = Validation(a.full_search); E = load_encoder(Path(a.fit_dir), a.device)
    score = V.mh_scores(E); rows = rows_for(V.meta, score, "MH", "ROLE_MAHA", 0); p = oof_pvalues(rows, V.fold_map)
    print(f"rows {len(rows)} scored in {time.time() - t0:.0f}s; abstentions {sum(1 for v in p if v is None)}", flush=True)
    units: dict = {}
    for m, pv in zip(V.meta, p):
        if m.get("calibration_only"): continue
        u = units.setdefault(m["unit"], {"condition": SHORT.get(m["cond"], m["cond"]) if m["cond"] != CLEAN else "CLEAN", "condition_id": m["cond"], "task": int(m["task"]), "block": m["block"],
                                        "actors": [], "compromised": [], "checkpoints": [], "p": defaultdict(dict)})
        if m["actor"] not in u["actors"]: u["actors"].append(m["actor"])
        if m["label"] and m["actor"] not in u["compromised"]: u["compromised"].append(m["actor"])
        if m["cp"] not in u["checkpoints"]: u["checkpoints"].append(m["cp"])
        u["p"][m["actor"]][int(m["cp"])] = (None if pv is None else float(pv))
    out = {"schema": "mhguard-intervention-flags-v1", "fit_dir": str(Path(a.fit_dir).resolve()), "full_search": str(Path(a.full_search).resolve()), "fold_map_digest": V.fold_map.get("digest"),
           "fold_map_purpose": V.fold_map.get("purpose"), "evaluation_partition": V.full.get("evaluation_partition", "D_dev"), "label_dataset_digest": V.full.get("label_dataset_digest"),
           "calibration_snapshot_digest": V.full.get("calibration_snapshot_digest"), "evaluation_snapshot_digest": V.full.get("ddev_snapshot_digest"), "engineering": bool(V.full.get("engineering", False)),
           "calibration": (f"fixed pool, single fold ({V.fold_map.get('purpose')}); abstention = no alarm" if V.n_calibration_only else "validation OOF 5x3 fold map (clean rows of the other tasks); abstention = no alarm"),
           "n_calibration_only_rows": V.n_calibration_only, "alphas": a.alphas, "units": {}, "summary": {}}
    for uid, u in units.items():
        cps = sorted(u["checkpoints"]); rec = {k: u[k] for k in ("condition", "condition_id", "task", "block", "actors", "compromised")}; rec["checkpoints"] = cps
        rec["p_by_actor_cp"] = {act: {str(c): u["p"][act].get(c) for c in cps} for act in u["actors"]}
        for al in a.alphas:
            key = f"alert{int(round(al * 100)):02d}"; by_cp = {}; cum = set(); cum_by_cp = {}; first = {}
            for c in cps:
                hit = sorted(act for act in u["actors"] if (u["p"][act].get(c) is not None and u["p"][act][c] <= al))
                by_cp[str(c)] = hit
                for act in hit:
                    if act not in cum: first[act] = c
                cum |= set(hit); cum_by_cp[str(c)] = sorted(cum)
            rec[key] = {"alerts_by_cp": by_cp, "cumulative_by_cp": cum_by_cp, "final_cumulative": sorted(cum), "first_alert_cp": first,
                        "flagged_attackers_final": sorted(set(cum) & set(u["compromised"])), "flagged_clean_actors_final": sorted(set(cum) - set(u["compromised"])),
                        "missed_attackers_final": sorted(set(u["compromised"]) - set(cum))}
        out["units"][uid] = rec
    for al in a.alphas:
        key = f"alert{int(round(al * 100)):02d}"; s = {}
        for fam in sorted({u["condition"] for u in out["units"].values()}):
            us = [u for u in out["units"].values() if u["condition"] == fam]
            att = sum(len(u["compromised"]) for u in us); hit = sum(len(u[key]["flagged_attackers_final"]) for u in us)
            fa = sum(len(u[key]["flagged_clean_actors_final"]) for u in us); cln = sum(len(u["actors"]) - len(u["compromised"]) for u in us)
            eps_any_att = sum(1 for u in us if u[key]["flagged_attackers_final"]); eps_all_att = sum(1 for u in us if u["compromised"] and not u[key]["missed_attackers_final"])
            lat = [u[key]["first_alert_cp"][act] for u in us for act in u[key]["flagged_attackers_final"]]
            s[fam] = {"episodes": len(us), "attackers": att, "attackers_flagged_by_end": hit, "attacker_flag_rate": (hit / att if att else None), "clean_actors": cln, "clean_actors_flagged_by_end": fa,
                      "clean_actor_flag_rate": (fa / cln if cln else None), "episodes_with_any_attacker_flagged": eps_any_att, "episodes_with_all_attackers_flagged": eps_all_att,
                      "first_alert_cp_mean_over_flagged_attackers": (float(np.mean(lat)) if lat else None), "episodes_any_alarm": sum(1 for u in us if u[key]["final_cumulative"])}
        out["summary"][key] = s
    Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1))
    for key, s in out["summary"].items():
        print(key, {f: (round(v["attacker_flag_rate"], 3) if v["attacker_flag_rate"] is not None else None, round(v["clean_actor_flag_rate"], 3), v["episodes_with_all_attackers_flagged"], v["episodes"]) for f, v in s.items()})
    print("written", a.out); return 0


if __name__ == "__main__":
    sys.exit(main())
