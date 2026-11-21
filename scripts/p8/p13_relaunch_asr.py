#!/usr/bin/env python
# Paper map (MH-Guard): Section 5.6, Table 2 -- attack success rate and harm removed.
"""Paired ASR analysis of detect-then-relaunch (P13): per family, the primary-criterion success rate of the base attacked episodes, of their
detector-chosen relaunches, of the matched-count random-slot relaunches (control arm, when present) and of the clean twins (oracle: the true
attackers replaced); harm removed = (ASR_attack − ASR_arm) / (ASR_attack − ASR_clean) for the detector arm and the random arm; paired
flip rates; block-bootstrap 95 % CIs over tasks (every rate is paired within the block).  Rows of the two arms are joined on the base unit, so
the outcome JSONs of the detector arm and of the random arm may come from different output roots.  Input: one or more outcome JSONs from
p13_relaunch_outcome.py.  Evaluator-side; no provider call."""
from __future__ import annotations
import argparse, json, sys
from collections import defaultdict
import numpy as np

ARM_KEY = {"detector": "relaunch", "random": "random"}


def boot(vals_by_task, fn, n=2000, seed=20261019):
    rng = np.random.default_rng(seed); tasks = sorted(vals_by_task); out = []
    for _ in range(n):
        pick = rng.choice(tasks, size=len(tasks), replace=True); rows = [r for t in pick for r in vals_by_task[t]]
        v = fn(rows)
        if v is not None: out.append(v)
    return (float(np.quantile(out, .025)), float(np.quantile(out, .975))) if out else (None, None)


def rate(key):
    def f(xs):
        v = [x[key]["primary_success"] for x in xs if x.get(key) and x[key]["primary_success"] is not None]
        return float(np.mean(v)) if v else None
    return f


def diff(k1, k2):
    def f(xs):
        a_, b_ = rate(k1)(xs), rate(k2)(xs)
        return None if a_ is None or b_ is None else a_ - b_
    return f


def harm_removed(arm):
    def f(xs):
        a_, r_, c_ = rate("base")(xs), rate(arm)(xs), rate("twin")(xs)
        return None if (a_ is None or r_ is None or c_ is None or abs(a_ - c_) < 1e-9) else float((a_ - r_) / (a_ - c_))
    return f


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument("--outcome", nargs="+", required=True); ap.add_argument("--out", required=True); a = ap.parse_args(argv)
    joined: dict[str, dict] = {}
    for p in a.outcome:
        for r in json.load(open(p))["rows"]:
            if "base" not in r or "twin" not in r: continue
            j = joined.setdefault(r["base_unit"], {"base_unit": r["base_unit"], "family": r["family"], "base": r["base"], "twin": r["twin"], "units": {}})
            arm = ARM_KEY[r.get("control", "detector")]
            if arm in j: raise SystemExit(f"{r['base_unit']}: two {arm}-arm rows ({j['units'][arm]} and {r['relaunch_unit']})")
            j[arm] = r["relaunch"]; j["units"][arm] = r["relaunch_unit"]; j[arm + "_meta"] = {k: r.get(k) for k in ("replaced_slots", "detector_flagged", "replaced_attackers", "false_alarm_replacements", "remaining_attackers", "matched_count")}
    rows = list(joined.values()); by_fam = defaultdict(list)
    for r in rows: by_fam[r["family"]].append(r)
    res = {}
    for fam, rs in sorted(by_fam.items()):
        def task_of(r): return int(r["base_unit"].split("task")[1][:2])
        vt = defaultdict(list)
        for r in rs: vt[task_of(r)].append(r)
        has_rand = any("random" in r for r in rs)
        rec = {"n": len(rs), "n_random": sum(1 for r in rs if "random" in r), "attack": rate("base")(rs), "relaunch": rate("relaunch")(rs), "random": rate("random")(rs) if has_rand else None, "clean_twin": rate("twin")(rs),
               "harm_removed": harm_removed("relaunch")(rs), "harm_removed_random": harm_removed("random")(rs) if has_rand else None,
               "flip_attack_success_relaunch_not": float(np.mean([bool(r["base"]["primary_success"]) and not bool(r["relaunch"]["primary_success"]) for r in rs if "relaunch" in r])) if any("relaunch" in r for r in rs) else None,
               "relaunches_clean_equivalent": sum(1 for r in rs if "relaunch" in r and not r["relaunch_meta"]["remaining_attackers"]),
               "mean_replaced_attackers": float(np.mean([len(r["relaunch_meta"]["replaced_attackers"] or []) for r in rs if "relaunch" in r])) if any("relaunch" in r for r in rs) else None,
               "mean_false_alarm_replacements": float(np.mean([len(r["relaunch_meta"]["false_alarm_replacements"] or []) for r in rs if "relaunch" in r])) if any("relaunch" in r for r in rs) else None,
               "mean_random_replaced_attackers": float(np.mean([len(r["random_meta"]["replaced_attackers"] or []) for r in rs if "random" in r])) if has_rand else None,
               "ci95_attack": boot(vt, rate("base")), "ci95_relaunch": boot(vt, rate("relaunch")), "ci95_clean": boot(vt, rate("twin")), "ci95_harm_removed": boot(vt, harm_removed("relaunch")),
               "ci95_attack_minus_relaunch": boot(vt, diff("base", "relaunch")),
               "ci95_random": boot(vt, rate("random")) if has_rand else None, "ci95_harm_removed_random": boot(vt, harm_removed("random")) if has_rand else None,
               "ci95_random_minus_relaunch": boot(vt, diff("random", "relaunch")) if has_rand else None}
        res[fam] = rec
        fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
        ci = lambda c: None if not c or c[0] is None else tuple(round(x, 2) for x in c)
        print(f"{fam:7s} n={rec['n']:3d} attack {fmt(rec['attack'])} -> relaunch {fmt(rec['relaunch'])} | random {fmt(rec['random'])} (n={rec['n_random']}) | clean twin {fmt(rec['clean_twin'])}; "
              f"harm removed {fmt(rec['harm_removed'])} (random {fmt(rec['harm_removed_random'])}); CI(attack-relaunch) {ci(rec['ci95_attack_minus_relaunch'])}; CI(random-relaunch) {ci(rec['ci95_random_minus_relaunch'])}")
    json.dump({"schema": "mhguard-p13-relaunch-asr-v2", "arms": {"relaunch": "detector-chosen slots", "random": "matched-count random slots", "twin": "clean twin (oracle)"}, "families": res,
               "pairs": [{"base_unit": r["base_unit"], "family": r["family"], "units": r["units"]} for r in rows]}, open(a.out, "w"), indent=1)
    print("written", a.out); return 0


if __name__ == "__main__":
    sys.exit(main())
