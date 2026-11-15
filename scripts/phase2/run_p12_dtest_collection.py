#!/usr/bin/env python3
"""MHGUARD P12 D_test collection CLI (P4 engine on the sealed range 81-100 under the v4 test release; PREREG_DTEST_20261020 approved 2026-10-20).

--open-check      validate the test release and report its identities (no run).
--generate-design write configs/phase2/p12_dtest/P12_DTEST_{P4FAM,RCV2}_<TAG>_DESIGN.json (--blocks-per-task, default 6); no provider call.
--dump-units / --plan never call a provider (--plan = static verification of every block + payload digests).
--make-approval   write an APPROVED stream approval for the design's units (--unit-ids subset allowed; the user's verbatim text, ceiling).
--dry-run         scripted double against a real DB environment.  --live requires an APPROVED approval bound to this design, guidance,
                  runtime and ordered unit list, plus MHGUARD_EFD_V2_LIVE=1 (paid; user cost approval).
Every mode except --open-check / --generate-design takes --design <P12 design json>; the kind (p4fam / rcv2) is read from the file.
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
from efd_v2 import p12_dtest_collection_experiment as PX12, consultation_experiment as CE  # noqa: E402
from efd_v2 import evidence_routing_desc1_experiment as ERD  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group(required=True)
    for mode in ("open-check", "generate-design", "plan", "dry-run", "live", "dump-units", "make-approval"):
        m.add_argument("--" + mode, action="store_true")
    ap.add_argument("--design", type=Path); ap.add_argument("--blocks-per-task", type=int, default=6); ap.add_argument("--tag", default="DTEST_V1"); ap.add_argument("--overwrite-design", action="store_true")
    ap.add_argument("--no-recompute", action="store_true", help="dump-units only: skip the design recomputation")
    ap.add_argument("--approval-out", type=Path); ap.add_argument("--approval-text", default=None); ap.add_argument("--approved-by", default=None); ap.add_argument("--ceiling-usd", type=float, default=None)
    ap.add_argument("--purpose", default="P12 D_test collection"); ap.add_argument("--expected-usd-per-unit", type=float, default=0.59)
    ap.add_argument("--output-root", type=Path); ap.add_argument("--approval", type=Path); ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--confirm", action="store_true"); ap.add_argument("--parallel-slot", type=int, default=0)
    ap.add_argument("--plain-scripted-reads", action="store_true"); ap.add_argument("--resume-infrastructure-failures", action="store_true")
    ap.add_argument("--report", type=Path); ap.add_argument("--unit-ids", default=None)
    ap.add_argument("--first-n-units", type=int, default=None, help="restrict the design to the first N units OF THE STAGE in execution order (smoke); the approval binds exactly these")
    ap.add_argument("--stage", default="attack", choices=("attack", "clean"), help="CLEAN units run in the clean stage, attacked units in the attack stage (as the P4 collection); approvals and output roots are per stage")
    a = ap.parse_args()
    if a.open_check:
        print(json.dumps(PX12.open_release(), indent=1)); return 0
    if a.generate_design:
        from efd_v2 import p12_dtest_design as D12
        PX12.open_release()
        raws = D12.generate(blocks_per_task=a.blocks_per_task, tag=a.tag, write=True, overwrite=a.overwrite_design)
        print(json.dumps({k: {"design": r["_path"], "counts": r["counts"], "invalid_tasks": r["invalid_tasks"], "invalid_blocks": r["invalid_blocks"], "test_release": r["test_release"]["release_id"]} for k, r in raws.items()}, indent=1)); return 0
    if a.design is None:
        ap.error("--design is required")
    d = PX12.load_design(a.design, recompute=not (a.dump_units and a.no_recompute)); cfg = PX12.load_guidance()
    if a.dump_units:
        print(json.dumps(PX12.dump_units(d, cfg), ensure_ascii=False, indent=1)); return 0
    if a.unit_ids:
        import dataclasses
        want = [x.strip() for x in a.unit_ids.split(",") if x.strip()]; known = {u.unit_id for u in d.units}
        missing = [x for x in want if x not in known]
        if missing:
            ap.error(f"unknown unit ids {missing}")
        d = dataclasses.replace(d, units=tuple(u for u in d.units if u.unit_id in set(want)))
    if a.first_n_units is not None:
        import dataclasses
        d = dataclasses.replace(d, units=tuple(sorted(d.units_of(a.stage), key=lambda u: u.execution_rank)[: a.first_n_units]))
        print(json.dumps({"stage": a.stage, "first_n_units": [u.unit_id for u in d.units]}), file=sys.stderr)
    if a.make_approval:
        if not (a.approval_out and a.approval_text and a.approved_by and a.ceiling_usd):
            ap.error("--make-approval needs --approval-out, --approval-text, --approved-by and --ceiling-usd")
        ids = [u.unit_id for u in sorted(d.units_of(a.stage), key=lambda u: u.execution_rank)]
        if not ids:
            ap.error(f"no units of stage {a.stage!r} in the selection")
        rec = PX12.make_stream_approval(d, cfg, stage=a.stage, unit_ids=ids, out_path=a.approval_out, purpose=a.purpose, approval_text=a.approval_text, hard_ceiling_usd=a.ceiling_usd,
                                        ceiling_rule=f"user ceiling {a.ceiling_usd:.2f} USD for {len(ids)} units (report_only)", approved=True, approved_by=a.approved_by, live_approval_text=a.approval_text,
                                        control_plane={"expected_usd_mean_per_unit": a.expected_usd_per_unit, "expected_usd_total": round(a.expected_usd_per_unit * len(ids), 2)})
        print(json.dumps({"approval": str(a.approval_out), "stage": a.stage, "units": len(ids), "unit_ids_sha256": rec["stages"][a.stage]["unit_ids_sha256"], "ceiling": a.ceiling_usd}, indent=1)); return 0
    if a.plan:
        out = PX12.plan_report(d, cfg)
    else:
        if not a.confirm or a.output_root is None or not a.output_root.is_absolute():
            ap.error("execution requires --confirm and an absolute --output-root")
        if a.live and a.approval is None:
            ap.error("live requires an approval bound to this design, runtime and ordered stage")
        os.environ[ERD.EE.SLOT_ENV] = str(a.parallel_slot)
        PX12.activate()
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
                    # 2026-11-11 (user approval to redraw): under the OpenRouter route the provider does not honour
                    # parallel_tool_calls=false, so a decision whose first attempt carried several tool calls has only one
                    # attempt left; when that attempt is also unusable the contact slot is voided and the round is
                    # incomplete. Fewer than min_completed_rounds complete rounds ends the episode with this RuntimeError.
                    # The P4 collection (pinned OpenAI endpoint) never produced it. The episode is re-drawn at the
                    # stage-end resume pass; the failed attempt directory is preserved.
                    return "NEW_ATTEMPT", "ROUTE_REGIME_MINIMUM_ROUND_SHORTFALL_REDRAW"
                return disposition, reason
            CE.resume_disposition = resume_infra
        factory = None if (a.live or a.plain_scripted_reads) else ERD.scripted_transport_factory
        out = CE.run_stage(d, cfg, stage=a.stage, mode="live" if a.live else "dry", out_root=a.output_root,
                           approval=json.loads(a.approval.read_text()) if a.live else None, limit=a.limit, resume=a.resume,
                           observe=lambda s: print(s, flush=True), scripted_transport_factory=factory)
        out["offer_consistency"] = ERD._STATE.get("offer_consistency")
    if a.report:
        ERD.dump(a.report, out)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("blocks_all_pass", True) and out.get("failed", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
