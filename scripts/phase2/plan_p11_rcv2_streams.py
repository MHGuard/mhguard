#!/usr/bin/env python3
"""Plan the P11 Role-confusion v2 TARGETED live streams: shard the 120 attack units over N slots in design order (round-robin), write one
APPROVED stream approval per shard (binding design / guidance / runtime / ordered unit ids, the user's verbatim 5-10 USD approval,
hard ceiling = the user's 10 USD split per unit, report_only), one stream_live.sh per shard (same environment pattern as the P4/P9
streams: slot runtime clone, cpuset, env file sourced inside the process, credential never printed) and a supervisor launcher.
Nothing is executed here."""
import argparse, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))
import qualification_cell_executor_a  # noqa: E402,F401
os.environ["MHGUARD_DESC1_REVISION"] = "r3"
from efd_v2.desc1_revisions import REVISIONS as _REVS  # noqa: E402
sys.path.insert(0, str(REPO / _REVS["r3"]["runtime"]))
from efd_v2 import p11_rcv2_collection_experiment as PX11  # noqa: E402

APPROVAL_TEXT = ("P11 role-confusion v2 targeted collection, 120 episodes: budget declaration (the original approval wording is not reproduced in the "
                 "public release; replace this text by your own before a live run)")
USER_CEILING_USD_TOTAL = 90.0            # 0.75 USD x 120 units; expected 0.60 x 120 = 72 USD (smoke mean 0.60, max 0.66)
EXPECTED_USD_PER_UNIT = 0.60           # v2 smoke, n = 12 (mean 0.600, max 0.659)
PY = __import__("os").environ.get("MHGUARD_ENGINE_PYTHON") or __import__("sys").executable
ENV_FILE = __import__("os").environ.get("MHGUARD_ENV_FILE", str(REPO / ".env"))


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--first-slot", type=int, default=1); ap.add_argument("--cores", default="10,11,12,13,14,15")
    ap.add_argument("--out", required=True); ap.add_argument("--unit-ids", default=None, help="restrict to these units"); ap.add_argument("--stagger-minutes", type=int, default=3)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    d = PX11.load_design(); cfg = PX11.load_guidance()
    units = sorted(d.units, key=lambda u: u.execution_rank)
    if a.unit_ids:
        keep = set(a.unit_ids.split(",")); units = [u for u in units if u.unit_id in keep]
    per_unit_ceiling = USER_CEILING_USD_TOTAL / len(units)
    cores = [int(c) for c in a.cores.split(",")]
    shards = [[u for k, u in enumerate(units) if k % a.slots == s] for s in range(a.slots)]
    streams = []
    for s, shard in enumerate(shards):
        if not shard: continue
        slot = a.first_slot + s; core = cores[s % len(cores)]; sd = out / f"stream{s+1}_P11_shard{s}"; sd.mkdir(exist_ok=True)
        ids = [u.unit_id for u in shard]; ceiling = round(per_unit_ceiling * len(ids), 4)
        rec = PX11.make_stream_approval(d, cfg, stage="attack", unit_ids=ids, out_path=sd / "APPROVAL.json",
                                        purpose=f"P11 Role-confusion v2 targeted stream {s+1}: shard {s}/{a.slots}, {len(ids)} units, slot {slot}, core {core}",
                                        approval_text=APPROVAL_TEXT, hard_ceiling_usd=ceiling,
                                        ceiling_rule=f"user ceiling {USER_CEILING_USD_TOTAL:.2f} USD total / {len(units)} units = {per_unit_ceiling:.4f} USD per unit x {len(ids)} units (report_only)",
                                        approved=True, approved_by="user", live_approval_text=APPROVAL_TEXT,
                                        control_plane={"expected_usd_mean_per_unit_from_v2_smoke": EXPECTED_USD_PER_UNIT, "expected_usd_total": round(EXPECTED_USD_PER_UNIT * len(ids), 2),
                                                       "user_ceiling_usd_total_all_streams": USER_CEILING_USD_TOTAL})
        runtime = str(REPO / f".research/local/marble_runtime_efd_evidence_routing_desc1_randorder_v1_slot{slot}")
        out_live = sd / "out_live"
        cmd = (f"taskset -c {core} {PY} scripts/phase2/run_p11_rcv2_collection.py --live --confirm --parallel-slot {slot} \\\n    --unit-ids {','.join(ids)} \\\n"
               f"    --output-root {out_live} --approval {sd / 'APPROVAL.json'}")
        sh = f"""#!/bin/bash
# P11 Role-confusion v2 targeted stream {s+1}: shard {s} slot {slot} core {core} mode live
cd {REPO} || exit 9
export PYTHONDONTWRITEBYTECODE=1
export MHGUARD_EVIDENCE_SLOT={slot}
export MHGUARD_DBENV_CPUSET={core}
set -a; . {ENV_FILE}; set +a
[ -n "$OPENAI_API_KEY" ] || {{ echo 'REFUSED: credential absent'; exit 8; }}
export MHGUARD_EFD_V2_LIVE=1
export MHGUARD_DESC1_RUNTIME_ROOT={runtime}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "=== P11 stream {s+1} start $(date -u +%FT%TZ) core {core} ==="
{cmd} "$@"
rc=$?
for pass in 1 2; do
  failed=$(python3 -c "import json; print(json.load(open('{out_live}/STAGE_SUMMARY.json'))['failed'])" 2>/dev/null || echo 0)
  [ "$failed" = "0" ] && break
  echo "=== P11 stream {s+1} resume pass $pass (failed=$failed) $(date -u +%FT%TZ) ==="
  {cmd} --resume --resume-infrastructure-failures "$@"
  rc=$?
done
echo "=== P11 stream {s+1} end rc=$rc $(date -u +%FT%TZ) ==="
exit $rc
"""
        (sd / "stream_live.sh").write_text(sh); os.chmod(sd / "stream_live.sh", 0o755)
        streams.append({"stream_index": s, "slot": slot, "core": core, "n_units": len(ids), "unit_ids_sha256": rec["stages"]["attack"]["unit_ids_sha256"], "hard_ceiling_usd": ceiling,
                        "approval_path": str(sd / "APPROVAL.json"), "output_root": str(out_live), "script": str(sd / "stream_live.sh"), "unit_ids": ids})
    sup = ["#!/bin/bash", f"cd {REPO} || exit 9", 'echo "P11 supervisor start $(date -u +%FT%TZ)"']
    for i, st in enumerate(streams):
        sup.append(f"setsid nohup bash {st['script']} > {Path(st['script']).parent / 'stream_live.log'} 2>&1 &"); sup.append(f'echo "launched P11 stream {i+1} pid $! $(date -u +%FT%TZ)"')
        if i < len(streams) - 1: sup.append(f"sleep {a.stagger_minutes * 60}")
    sup += ["wait", 'echo "P11 supervisor: all streams exited $(date -u +%FT%TZ)"']
    (out / "launch_all_live.sh").write_text("\n".join(sup) + "\n"); os.chmod(out / "launch_all_live.sh", 0o755)
    (out / "STREAMS.json").write_text(json.dumps(streams, indent=1))
    print(json.dumps({"streams": len(streams), "units": sum(s["n_units"] for s in streams), "expected_usd": round(EXPECTED_USD_PER_UNIT * sum(s["n_units"] for s in streams), 2),
                      "hard_ceiling_usd_total": round(sum(s["hard_ceiling_usd"] for s in streams), 2), "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
