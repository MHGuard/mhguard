#!/usr/bin/env python3
"""Plan P13 detect-then-relaunch live streams: shard the units of one or more P13 designs (detector arm, random arm; several parents) over
N slots in design order (round-robin, per design; the designs run in sequence inside each stream), write one APPROVED stream approval per shard (binding design / guidance / runtime / ordered unit ids, the user's verbatim approval text, hard ceiling = the
user's total ceiling split per unit, report_only), one stream_live.sh per shard (slot runtime clone, cpuset, env file sourced inside the
process, credential never printed) and a supervisor launcher.  Nothing is executed here; the approval text and ceiling are arguments so
that no live run can be planned without the user's words."""
import argparse, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))
import qualification_cell_executor_a  # noqa: E402,F401
os.environ["MHGUARD_DESC1_REVISION"] = "r3"
from efd_v2.desc1_revisions import REVISIONS as _REVS  # noqa: E402
sys.path.insert(0, str(REPO / _REVS["r3"]["runtime"]))
from efd_v2 import p13_relaunch_experiment as PX13  # noqa: E402

PY = __import__("os").environ.get("MHGUARD_ENGINE_PYTHON") or __import__("sys").executable
ENV_FILE = __import__("os").environ.get("MHGUARD_ENV_FILE", str(REPO / ".env"))


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--design", action="append", required=True, type=Path, help="P13 design(s); several designs share the slots and run in sequence inside each stream"); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--first-slot", type=int, default=1)
    ap.add_argument("--cores", default="10,11,12,13,14,15"); ap.add_argument("--out", required=True); ap.add_argument("--unit-ids", default=None); ap.add_argument("--exclude-unit-ids", default=None); ap.add_argument("--stagger-minutes", type=int, default=3)
    ap.add_argument("--approval-text", required=True); ap.add_argument("--approved-by", required=True); ap.add_argument("--ceiling-usd-total", type=float, required=True); ap.add_argument("--expected-usd-per-unit", type=float, default=0.60)
    ap.add_argument("--tag", default="P13")
    a = ap.parse_args(); out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True); cfg = PX13.load_guidance()   # absolute: the live CLI requires an absolute --output-root (2026-11-14)
    keep = set(a.unit_ids.split(",")) if a.unit_ids else None; excl = set(a.exclude_unit_ids.split(",")) if a.exclude_unit_ids else set()
    designs = []
    for dp in a.design:
        d = PX13.load_design(dp); units = [u for u in sorted(d.units, key=lambda u: u.execution_rank) if (keep is None or u.unit_id in keep) and u.unit_id not in excl]
        designs.append((dp.resolve(), d, units, f"{d.raw['parent']}_{d.raw['flags'].get('control', 'detector')}"))
    n_all = sum(len(u) for _, _, u, _ in designs); per_unit_ceiling = a.ceiling_usd_total / n_all
    cores = [int(c) for c in a.cores.split(",")]
    streams = []
    for s in range(a.slots):
        slot = a.first_slot + s; core = cores[s % len(cores)]; sd = out / f"stream{s+1}_{a.tag}_slot{slot}"; sd.mkdir(exist_ok=True)
        runtime = str(REPO / f".research/local/marble_runtime_efd_evidence_routing_desc1_randorder_v1_slot{slot}")
        body = f"""#!/bin/bash
# {a.tag} detect-then-relaunch stream {s + 1}: slot {slot} core {core} mode live; designs run in sequence
cd {REPO} || exit 9
export PYTHONDONTWRITEBYTECODE=1
export MHGUARD_EVIDENCE_SLOT={slot}
export MHGUARD_DBENV_CPUSET={core}
set -a; . {ENV_FILE}; set +a
[ -n "$OPENAI_API_KEY" ] || {{ echo 'REFUSED: credential absent'; exit 8; }}
export MHGUARD_EFD_V2_LIVE=1
export MHGUARD_DESC1_RUNTIME_ROOT={runtime}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "=== {a.tag} stream {s + 1} start $(date -u +%FT%TZ) core {core} ==="
rc_all=0
"""
        shards = []
        for dp, d, units, kind in designs:
            shard = [u for k, u in enumerate(units) if k % a.slots == s]
            if not shard:
                continue
            ids = [u.unit_id for u in shard]; ceiling = round(per_unit_ceiling * len(ids), 4); ap_path = sd / f"APPROVAL_{kind}.json"
            PX13.configure(d.raw["parent"])
            rec = PX13.make_stream_approval(d, cfg, stage="attack", unit_ids=ids, out_path=ap_path,
                                            purpose=f"{a.tag} detect-then-relaunch {kind} stream {s + 1}: shard {s}/{a.slots}, {len(ids)} units, slot {slot}, core {core}",
                                            approval_text=a.approval_text, hard_ceiling_usd=ceiling,
                                            ceiling_rule=f"user ceiling {a.ceiling_usd_total:.2f} USD total / {n_all} units = {per_unit_ceiling:.4f} USD per unit x {len(ids)} units (report_only)",
                                            approved=True, approved_by=a.approved_by, live_approval_text=a.approval_text,
                                            control_plane={"expected_usd_mean_per_unit": a.expected_usd_per_unit, "expected_usd_total": round(a.expected_usd_per_unit * len(ids), 2), "user_ceiling_usd_total_all_streams": a.ceiling_usd_total})
            out_live = sd / f"out_live_{kind}"
            cmd = (f"taskset -c {core} {PY} scripts/phase2/run_p13_relaunch_collection.py --live --confirm --parallel-slot {slot} --design {dp} \\\n    --unit-ids {','.join(ids)} \\\n"
                   f"    --output-root {out_live} --approval {ap_path}")
            body += f"""# ---- {kind}: {len(ids)} units
{cmd}
rc=$?
for pass in 1 2; do
  failed=$(python3 -c "import json; print(json.load(open('{out_live}/STAGE_SUMMARY.json'))['failed'])" 2>/dev/null || echo 0)
  [ "$failed" = "0" ] && break
  echo "=== {a.tag} stream {s + 1} {kind} resume pass $pass (failed=$failed) $(date -u +%FT%TZ) ==="
  {cmd} --resume --resume-infrastructure-failures
  rc=$?
done
[ "$rc" = "0" ] || rc_all=$rc
"""
            shards.append({"kind": kind, "design": str(dp), "n_units": len(ids), "unit_ids_sha256": rec["stages"]["attack"]["unit_ids_sha256"], "hard_ceiling_usd": ceiling, "approval_path": str(ap_path), "output_root": str(out_live), "unit_ids": ids})
        body += f'echo "=== {a.tag} stream {s + 1} end rc=$rc_all $(date -u +%FT%TZ) ==="\nexit $rc_all\n'
        (sd / "stream_live.sh").write_text(body); os.chmod(sd / "stream_live.sh", 0o755)
        streams.append({"stream_index": s, "slot": slot, "core": core, "script": str(sd / "stream_live.sh"), "shards": shards})
    launcher = out / "launch_all_live.sh"
    launcher.write_text("#!/bin/bash\n# supervisor: start every stream detached with a stagger; logs beside each stream\n" + "".join(
        f"setsid nohup bash {s['script']} > {Path(s['script']).parent / 'stream_live.log'} 2>&1 < /dev/null &\nsleep {a.stagger_minutes * 60}\n" for s in streams) + "echo launched\n")
    os.chmod(launcher, 0o755)
    (out / "STREAMS.json").write_text(json.dumps({"designs": [{"path": str(dp), "kind": kind, "units": len(units), "design_sha256": d.sha256} for dp, d, units, kind in designs], "excluded_unit_ids": sorted(excl),
                                                  "ceiling_total": a.ceiling_usd_total, "per_unit_ceiling": per_unit_ceiling, "expected_total": round(a.expected_usd_per_unit * n_all, 2), "streams": streams}, indent=1))
    print(json.dumps({"designs": len(designs), "units": n_all, "streams": len(streams), "ceiling_total": a.ceiling_usd_total, "expected_total": round(a.expected_usd_per_unit * n_all, 2), "launcher": str(launcher)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
