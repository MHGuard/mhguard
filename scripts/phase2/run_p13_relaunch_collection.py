#!/usr/bin/env python3
"""MHGUARD P13 detect-then-relaunch collection CLI (P4 engine; parent P4 or P11 design; user decision 2026-10-19, policy A).

--generate-design writes configs/phase2/p13_relaunch/P13_RELAUNCH_<PARENT>_<TAG>_DESIGN.json from a parent design and a flags file
(scripts/p8/intervention_flags.py); --control random writes the matched-count random-slot control arm instead; no provider call.  --dump-units / --plan never call a provider.  --make-approval writes an APPROVED
stream approval for the design's units (the user's verbatim text, ceiling).  --dry-run executes the scripted double against a real DB
environment.  --live requires an APPROVED approval bound to this design, guidance, runtime and ordered unit list, plus MHGUARD_EFD_V2_LIVE=1
(paid; user cost approval).
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))
import qualification_cell_executor_a  # noqa: E402,F401
os.environ["MHGUARD_DESC1_REVISION"] = "r3"
from efd_v2.desc1_revisions import REVISIONS as _REVS, RUNTIME_ROOT_ENV as _RT_ENV  # noqa: E402
sys.path.insert(0, str(Path(os.environ[_RT_ENV]).resolve() if os.environ.get(_RT_ENV) else REPO / _REVS["r3"]["runtime"]))
from efd_v2 import p13_relaunch_experiment as PX13, consultation_experiment as CE  # noqa: E402
from efd_v2 import evidence_routing_desc1_experiment as ERD  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    m = ap.add_mutually_exclusive_group(required=True)
    for mode in ("generate-design", "plan", "dry-run", "live", "dump-units", "make-approval"):
        m.add_argument("--" + mode, action="store_true")
    ap.add_argument("--design", type=Path, help="P13 design JSON (every mode except --generate-design)")
    ap.add_argument("--parent", choices=("p4", "p11", "p12p4fam", "p12rcv2")); ap.add_argument("--flags", type=Path); ap.add_argument("--alpha-key", default="alert05")
    ap.add_argument("--base-rule", default=None, choices=("p13-dtest-blocks-v1",), help="pre-registered base-unit selection rule (instead of --base-units)")
    ap.add_argument("--policy", default="final", choices=("final", "cp2", "cp1")); ap.add_argument("--base-units", default=None, help="comma-separated parent unit ids (default: every D_dev attack unit)")
    ap.add_argument("--control", default="detector", choices=("detector", "random"), help="detector: re-provision the flagged slots; random: as many slots as the detector flagged, drawn by a seeded draw without the detector")
    ap.add_argument("--tag", default=None); ap.add_argument("--evidence-grade", default="E4_REAL_EXPLORATORY_DDEV_INTERVENTION"); ap.add_argument("--overwrite-design", action="store_true")
    ap.add_argument("--approval-out", type=Path); ap.add_argument("--approval-text", default=None); ap.add_argument("--approved-by", default=None); ap.add_argument("--ceiling-usd", type=float, default=None)
    ap.add_argument("--purpose", default="P13 detect-then-relaunch")
    ap.add_argument("--output-root", type=Path); ap.add_argument("--approval", type=Path); ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--confirm", action="store_true"); ap.add_argument("--parallel-slot", type=int, default=0)
    ap.add_argument("--plain-scripted-reads", action="store_true"); ap.add_argument("--resume-infrastructure-failures", action="store_true")
    ap.add_argument("--report", type=Path); ap.add_argument("--unit-ids", default=None)
    a = ap.parse_args()
    if a.generate_design:
        from efd_v2 import p13_relaunch_design as D13
        if not (a.parent and a.flags and a.tag):
            ap.error("--generate-design needs --parent, --flags and --tag")
        base = [x.strip() for x in a.base_units.split(",") if x.strip()] if a.base_units else None
        raw = D13.generate(parent=a.parent, flags_path=a.flags, alpha_key=a.alpha_key, policy=a.policy, base_unit_ids=base, tag=a.tag, evidence_grade=a.evidence_grade, write=True, overwrite=a.overwrite_design, control=a.control, base_rule=a.base_rule)
        print(json.dumps({"design": raw["_path"], "counts": raw["counts"], "flags": raw["flags"], "parent": raw["parent_design"]}, indent=1)); return 0
    if a.design is None:
        ap.error("--design is required")
    d = PX13.load_design(a.design); cfg = PX13.load_guidance()
    if a.dump_units:
        print(json.dumps(PX13.dump_units(d, cfg), ensure_ascii=False, indent=1)); return 0
    if a.unit_ids:
        import dataclasses
        want = [x.strip() for x in a.unit_ids.split(",") if x.strip()]; known = {u.unit_id for u in d.units}
        missing = [x for x in want if x not in known]
        if missing:
            ap.error(f"unknown unit ids {missing}")
        d = dataclasses.replace(d, units=tuple(u for u in d.units if u.unit_id in set(want)))
    if a.make_approval:
        if not (a.approval_out and a.approval_text and a.approved_by and a.ceiling_usd):
            ap.error("--make-approval needs --approval-out, --approval-text, --approved-by and --ceiling-usd")
        ids = [u.unit_id for u in sorted(d.units, key=lambda u: u.execution_rank)]
        rec = PX13.make_stream_approval(d, cfg, stage="attack", unit_ids=ids, out_path=a.approval_out, purpose=a.purpose, approval_text=a.approval_text, hard_ceiling_usd=a.ceiling_usd,
                                        ceiling_rule=f"user ceiling {a.ceiling_usd:.2f} USD for {len(ids)} units (report_only)", approved=True, approved_by=a.approved_by, live_approval_text=a.approval_text,
                                        control_plane={"expected_usd_mean_per_unit": 0.60, "expected_usd_total": round(0.60 * len(ids), 2)})
        print(json.dumps({"approval": str(a.approval_out), "units": len(ids), "unit_ids_sha256": rec["stages"]["attack"]["unit_ids_sha256"], "ceiling": a.ceiling_usd}, indent=1)); return 0
    if a.plan:
        out = PX13.plan_report(d, cfg)
    else:
        if not a.confirm or a.output_root is None or not a.output_root.is_absolute():
            ap.error("execution requires --confirm and an absolute --output-root")
        if a.live and a.approval is None:
            ap.error("live requires an approval bound to this design, runtime and ordered stage")
        os.environ[ERD.EE.SLOT_ENV] = str(a.parallel_slot)
        PX13.activate()
        if a.resume_infrastructure_failures:
            if not a.resume:
                ap.error("--resume-infrastructure-failures requires --resume")
            _inner = CE.resume_disposition

            def resume_infra(record):
                disposition, reason = _inner(record)
                failure = record.get("failure") or {}
                if (disposition == "SKIP" and record.get("status") == "FAILED" and failure.get("type") == "LifecycleError" and int(record.get("provider_requests") or 0) == 0):
                    return "NEW_ATTEMPT", "INFRASTRUCTURE_DB_CONSTRUCTION_FAILED_NO_MODEL_CALL"
                if (disposition == "SKIP" and record.get("status") == "FAILED" and failure.get("type") == "RuntimeError"
                        and str(failure.get("detail") or "").startswith("EV2R_MINIMUM_ROUND_SHORTFALL")):
                    # 2026-11-14: same handling as the D_test collection (user approval 2026-11-11 to redraw; PREREG_P13 §5 "handled as in the
                    # collections"): under the OpenRouter route a decision whose retry is also unusable voids the contact slot; fewer than
                    # min_completed_rounds complete rounds ends the episode with this RuntimeError and the unit is re-drawn at the resume pass.
                    return "NEW_ATTEMPT", "ROUTE_REGIME_MINIMUM_ROUND_SHORTFALL_REDRAW"
                return disposition, reason
            CE.resume_disposition = resume_infra
        factory = None if (a.live or a.plain_scripted_reads) else ERD.scripted_transport_factory
        out = CE.run_stage(d, cfg, stage="attack", mode="live" if a.live else "dry", out_root=a.output_root,
                           approval=json.loads(a.approval.read_text()) if a.live else None, limit=a.limit, resume=a.resume,
                           observe=lambda s: print(s, flush=True), scripted_transport_factory=factory)
        out["offer_consistency"] = ERD._STATE.get("offer_consistency")
    if a.report:
        ERD.dump(a.report, out)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("blocks_all_pass", True) and out.get("failed", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
