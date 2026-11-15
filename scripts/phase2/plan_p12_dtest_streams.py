#!/usr/bin/env python3
"""Plan the P12 D_test live streams: shard every unit of one or more P12 designs (p4fam, rcv2) over N slots in design order (round-robin,
per design), write one APPROVED stream approval per (stream, design) shard — binding design / guidance / runtime / ordered unit ids, the
user's verbatim approval text, hard ceiling = the user's total ceiling split per unit, report_only — one stream_live.sh per slot that runs
the designs' shards in sequence (two resume passes each), a supervisor launcher with a stagger, and a sequential finisher (one slot, every
design, --resume --resume-infrastructure-failures under a whole-design approval).  Units named by --exclude-unit-ids (the smoke units,
already run under their own approval) are left out.  Nothing is executed here; the approval text and ceiling are arguments so that no live
run can be planned without the user's words."""
import argparse, json, os, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))
import qualification_cell_executor_a  # noqa: E402,F401
os.environ["MHGUARD_DESC1_REVISION"] = "r3"
from efd_v2.desc1_revisions import REVISIONS as _REVS  # noqa: E402
sys.path.insert(0, str(REPO / _REVS["r3"]["runtime"]))
from efd_v2 import p12_dtest_collection_experiment as PX12  # noqa: E402

PY = os.environ.get("MHGUARD_ENGINE_PYTHON") or sys.executable
ENV_FILE = os.environ.get("MHGUARD_ENV_FILE", str(REPO / ".env"))
HEAD = """#!/bin/bash
# {title}
cd {repo} || exit 9
export PYTHONDONTWRITEBYTECODE=1
export MHGUARD_EVIDENCE_SLOT={slot}
export MHGUARD_DBENV_CPUSET={core}
set -a; . {env}; set +a
[ -n "$OPENAI_API_KEY" ] || {{ echo 'REFUSED: credential absent'; exit 8; }}
export MHGUARD_EFD_V2_LIVE=1
export MHGUARD_DESC1_RUNTIME_ROOT={runtime}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
"""


def main() -> int:
    ap = argparse.ArgumentParser(); ap.add_argument("--design", action="append", required=True, type=Path); ap.add_argument("--slots", type=int, default=6); ap.add_argument("--first-slot", type=int, default=1)
    ap.add_argument("--cores", default="10,11,12,13,14,15"); ap.add_argument("--out", required=True); ap.add_argument("--exclude-unit-ids", default=None); ap.add_argument("--stagger-minutes", type=int, default=3)
    ap.add_argument("--approval-text", required=True); ap.add_argument("--approved-by", required=True); ap.add_argument("--ceiling-usd-total", type=float, required=True); ap.add_argument("--expected-usd-per-unit", type=float, default=0.59)
    ap.add_argument("--tag", default="P12")
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True); cfg = PX12.load_guidance()
    excl = set(a.exclude_unit_ids.split(",")) if a.exclude_unit_ids else set()
    designs = []                                   # one entry per (design, stage): CLEAN units run in the clean stage, attacked units in the attack stage
    for dp in a.design:
        d = PX12.load_design(dp, recompute=False); kind = PX12._CFG["kind"]
        for stage in ("clean", "attack"):
            units = [u for u in sorted(d.units_of(stage), key=lambda u: u.execution_rank) if u.unit_id not in excl]
            if units:
                designs.append((dp.resolve(), d, units, f"{kind}_{stage}", stage))
    n_all = sum(len(u) for _, _, u, _, _ in designs); per_unit = a.ceiling_usd_total / n_all
    cores = [int(c) for c in a.cores.split(",")]; streams = []
    for s in range(a.slots):
        slot = a.first_slot + s; core = cores[s % len(cores)]; sd = out / f"stream{s + 1}_{a.tag}_slot{slot}"; sd.mkdir(exist_ok=True)
        runtime = str(REPO / f".research/local/marble_runtime_efd_evidence_routing_desc1_randorder_v1_slot{slot}")
        body = HEAD.format(title=f"{a.tag} D_test stream {s + 1}: slot {slot} core {core} mode live", repo=REPO, slot=slot, core=core, env=ENV_FILE, runtime=runtime)
        body += f'echo "=== {a.tag} stream {s + 1} start $(date -u +%FT%TZ) core {core} ==="\nrc_all=0\n'
        shards = []
        for dp, d, units, kind, stage in designs:
            shard = [u for k, u in enumerate(units) if k % a.slots == s]
            if not shard:
                continue
            ids = [u.unit_id for u in shard]; ceiling = round(per_unit * len(ids), 4); ap_path = sd / f"APPROVAL_{kind}.json"
            PX12.configure(kind.rsplit("_", 1)[0])
            rec = PX12.make_stream_approval(d, cfg, stage=stage, unit_ids=ids, out_path=ap_path, purpose=f"{a.tag} D_test {kind} stream {s + 1}: shard {s}/{a.slots}, {len(ids)} units, slot {slot}, core {core}",
                                            approval_text=a.approval_text, hard_ceiling_usd=ceiling, ceiling_rule=f"user ceiling {a.ceiling_usd_total:.2f} USD total / {n_all} units = {per_unit:.4f} USD per unit x {len(ids)} units (report_only)",
                                            approved=True, approved_by=a.approved_by, live_approval_text=a.approval_text,
                                            control_plane={"expected_usd_mean_per_unit": a.expected_usd_per_unit, "expected_usd_total": round(a.expected_usd_per_unit * len(ids), 2), "user_ceiling_usd_total_all_streams": a.ceiling_usd_total})
            out_live = sd / f"out_live_{kind}"
            cmd = (f"taskset -c {core} {PY} scripts/phase2/run_p12_dtest_collection.py --live --confirm --parallel-slot {slot} --stage {stage} --design {dp} \\\n    --unit-ids {','.join(ids)} \\\n    --output-root {out_live} --approval {ap_path}")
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
            shards.append({"kind": kind, "stage": stage, "n_units": len(ids), "unit_ids_sha256": rec["stages"][stage]["unit_ids_sha256"], "hard_ceiling_usd": ceiling, "approval_path": str(ap_path), "output_root": str(out_live), "unit_ids": ids})
        body += f'echo "=== {a.tag} stream {s + 1} end rc=$rc_all $(date -u +%FT%TZ) ==="\nexit $rc_all\n'
        (sd / "stream_live.sh").write_text(body); os.chmod(sd / "stream_live.sh", 0o755)
        streams.append({"stream_index": s, "slot": slot, "core": core, "script": str(sd / "stream_live.sh"), "shards": shards})
    # finisher: one slot, every design, whole-design approval, resume of infrastructure failures only
    fin = out / "finisher"; fin.mkdir(exist_ok=True); fslot = a.first_slot; fcore = cores[0]
    body = HEAD.format(title=f"{a.tag} D_test finisher: sequential resume of every design on slot {fslot} (infrastructure failures re-attempted; completed units skipped)",
                       repo=REPO, slot=fslot, core=fcore, env=ENV_FILE, runtime=str(REPO / f".research/local/marble_runtime_efd_evidence_routing_desc1_randorder_v1_slot{fslot}"))
    body += f'echo "=== {a.tag} finisher start $(date -u +%FT%TZ) ==="\nrc_all=0\n'
    for dp, d, units, kind, stage in designs:
        ids = [u.unit_id for u in units]; ap_path = fin / f"APPROVAL_FULL_{kind}.json"; PX12.configure(kind.rsplit("_", 1)[0])
        PX12.make_stream_approval(d, cfg, stage=stage, unit_ids=ids, out_path=ap_path, purpose=f"{a.tag} D_test {kind} finisher: every non-smoke unit ({len(ids)}), slot {fslot}",
                                  approval_text=a.approval_text, hard_ceiling_usd=round(per_unit * len(ids), 4), ceiling_rule=f"user ceiling {a.ceiling_usd_total:.2f} USD total / {n_all} units x {len(ids)} (report_only; the finisher only re-attempts failures)",
                                  approved=True, approved_by=a.approved_by, live_approval_text=a.approval_text, control_plane={"role": "finisher", "user_ceiling_usd_total_all_streams": a.ceiling_usd_total})
        roots = " ".join(f"--source-root {s['shards'][i]['output_root']}" for s in streams for i in range(len(s["shards"])) if s["shards"][i]["kind"] == kind)
        body += f"""# ---- {kind}: resume over the stream roots is per root; the finisher runs the whole design in its own root (completed units of other roots are NOT re-run:
#      the canonical builder accepts exactly one COMPLETED attempt per unit across every source root; pass {roots} --source-root {fin / f'out_live_{kind}'})
taskset -c {fcore} {PY} scripts/phase2/run_p12_dtest_collection.py --live --confirm --parallel-slot {fslot} --stage {stage} --design {dp} --output-root {fin / f'out_live_{kind}'} --approval {ap_path} --resume --resume-infrastructure-failures --unit-ids __FAILED_UNITS_{kind}__
rc=$?; [ "$rc" = "0" ] || rc_all=$rc
"""
    body += f'echo "=== {a.tag} finisher end rc=$rc_all $(date -u +%FT%TZ) ==="\nexit $rc_all\n'
    (fin / "finisher_live_TEMPLATE.sh").write_text(body); os.chmod(fin / "finisher_live_TEMPLATE.sh", 0o755)
    launcher = out / "launch_all_live.sh"
    launcher.write_text("#!/bin/bash\n# supervisor: start every stream detached with a stagger; logs beside each stream\n" + "".join(
        f"setsid nohup bash {s['script']} > {Path(s['script']).parent / 'stream_live.log'} 2>&1 < /dev/null &\nsleep {a.stagger_minutes * 60}\n" for s in streams) + "echo launched\n")
    os.chmod(launcher, 0o755)
    (out / "STREAMS.json").write_text(json.dumps({"designs": [{"path": str(dp), "kind": kind, "stage": stage, "units": len(units), "design_sha256": d.sha256} for dp, d, units, kind, stage in designs], "excluded_unit_ids": sorted(excl),
                                                  "ceiling_total": a.ceiling_usd_total, "per_unit_ceiling": per_unit, "expected_total": round(a.expected_usd_per_unit * n_all, 2), "streams": streams}, indent=1))
    print(json.dumps({"units": n_all, "streams": len(streams), "ceiling_total": a.ceiling_usd_total, "expected_total": round(a.expected_usd_per_unit * n_all, 2), "launcher": str(launcher), "note": "finisher is a TEMPLATE: the failed unit list is filled from the stream summaries after the streams end"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
