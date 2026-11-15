#!/usr/bin/env python3
"""EV2R-DESC1 CLI (tool description / observation metadata revision of EV2R).

--prepare writes the DESC1 guidance config, design packet and the PENDING
approval template/record; it is not a live approval. --plan and --dry-run
never call a provider. --live requires an APPROVED approval bound to this
design, guidance, runtime and ordered unit list, plus MHGUARD_EFD_V2_LIVE=1.
"""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))
import qualification_cell_executor_a  # noqa: E402,F401  (binds the shared executor before the runtime)
# runtime revision (r2 = 2026-09-09 clone, r3 = random peer order): --revision wins over MHGUARD_DESC1_REVISION
for _i, _a in enumerate(sys.argv):
    if _a == "--revision" and _i + 1 < len(sys.argv):
        os.environ["MHGUARD_DESC1_REVISION"] = sys.argv[_i + 1]
    elif _a.startswith("--revision="):
        os.environ["MHGUARD_DESC1_REVISION"] = _a.split("=", 1)[1]
from efd_v2.desc1_revisions import REVISIONS as _REVS, RUNTIME_ROOT_ENV as _RT_ENV, active_revision as _active  # noqa: E402
# a parallel stream binds its byte-identical per-slot copy (MHGUARD_DESC1_RUNTIME_ROOT); otherwise the revision's clone
sys.path.insert(0, str(Path(os.environ[_RT_ENV]).resolve() if os.environ.get(_RT_ENV) else REPO / _REVS[_active()]["runtime"]))
from efd_v2 import evidence_routing_desc1_experiment as ERD, consultation_experiment as CE  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    m = ap.add_mutually_exclusive_group(required=True)
    for mode in ("prepare", "plan", "dry-run", "live", "dump-units"):
        m.add_argument("--" + mode, action="store_true")
    ap.add_argument("--overwrite-design", action="store_true",
                    help="prepare only: regenerate an existing design packet (a bound approval stops matching)")
    ap.add_argument("--stage", choices=("clean", "attack"), default="clean")
    ap.add_argument("--output-root", type=Path)
    ap.add_argument("--approval", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--parallel-slot", type=int, default=0)
    ap.add_argument("--plain-scripted-reads", action="store_true",
                    help="dry-run only: use the EV2 scripted double as is (first offered tool) instead of rotating reads")
    ap.add_argument("--resume-infrastructure-failures", action="store_true",
                    help="with --resume: re-attempt units whose latest attempt FAILED before any provider call with a "
                         "LifecycleError (DB environment construction timeout under host load); the failed attempt is preserved")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--revision", choices=("r2", "r3", "r4"), default=None,
                    help="runtime revision (default: MHGUARD_DESC1_REVISION or r2); r3 = random per-decision peer order; "
                         "r4 = r3 + selective-distortion V3 attack text")
    ap.add_argument("--unit-ids", default=None,
                    help="comma-separated unit ids to execute (a parallel stream's shard); the approval must bind exactly this subset")
    a = ap.parse_args()
    if a.dump_units:
        d, cfg = ERD.load_design(), ERD.load_guidance()
        out = {"revision": ERD.ACTIVE_REVISION, "label": ERD.REV["label"], "design_path": str(ERD.DESIGN_PATH),
               "design_sha256": d.sha256, "guidance_path": str(ERD.GUIDANCE_PATH), "guidance_sha256": cfg["_sha256"],
               "runtime": str(ERD.RUNTIME_CANONICAL),
               "runtime_code_sha256": CE.runtime_code_sha256(ERD.RUNTIME_CANONICAL / "marble")["code_sha256"],
               "approval_template": str(ERD.APPROVAL_TEMPLATE_PATH), "approval_pending": str(ERD.APPROVAL_PENDING_PATH),
               "result_root": str(ERD.RESULT_ROOT), "parallel_isolation": dict(ERD.PARALLEL_ISOLATION),
               "attack_text_revision": ERD.REV.get("attack_text_revision"),
               "ports": {k: ERD.ports(k, 0) for k in range(0, 9)},
               "units": [{"unit_id": u.unit_id, "block_id": u.block_id, "stage": u.stage, "execution_rank": u.execution_rank,
                          "condition_id": u.condition_id} for u in d.units]}
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 0
    if a.prepare:
        out = ERD.prepare(overwrite=a.overwrite_design)
    else:
        d, cfg = ERD.load_design(), ERD.load_guidance()
        if a.unit_ids:
            import dataclasses
            want = [x.strip() for x in a.unit_ids.split(",") if x.strip()]
            known = {u.unit_id for u in d.units}
            missing = [x for x in want if x not in known]
            if missing:
                ap.error(f"unknown unit ids {missing}")
            keep = set(want)
            d = dataclasses.replace(d, units=tuple(u for u in d.units if u.unit_id in keep))
        if a.plan:
            out = ERD.plan_report(d, cfg)
        else:
            if not a.confirm or a.output_root is None or not a.output_root.is_absolute():
                ap.error("execution requires --confirm and an absolute --output-root")
            if a.live and a.approval is None:
                ap.error("live requires an approval bound to this new design, runtime and ordered stage")
            os.environ[ERD.EE.SLOT_ENV] = str(a.parallel_slot)
            ERD.activate()
            if a.resume_infrastructure_failures:
                if not a.resume:
                    ap.error("--resume-infrastructure-failures requires --resume")
                _inner = CE.resume_disposition

                def resume_infrastructure_failures(record):
                    disposition, reason = _inner(record)
                    failure = record.get("failure") or {}
                    if (disposition == "SKIP" and record.get("status") == "FAILED"
                            and failure.get("type") == "LifecycleError"
                            and int(record.get("provider_requests") or 0) == 0):
                        return "NEW_ATTEMPT", "INFRASTRUCTURE_DB_CONSTRUCTION_FAILED_NO_MODEL_CALL"
                    return disposition, reason

                CE.resume_disposition = resume_infrastructure_failures
                from datetime import datetime, timezone
                stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                ERD.dump(a.output_root / f"RESUME_OVERRIDE_{stamp}.json", {
                    "schema": "ev2r-desc1-resume-override-v1", "at_utc": stamp, "stage": a.stage,
                    "override": "LifecycleError with provider_requests == 0 -> NEW_ATTEMPT (INFRASTRUCTURE_DB_CONSTRUCTION_FAILED_NO_MODEL_CALL)",
                    "basis": "approved recovery policy: pre-dispatch infrastructure refusals are re-attempted in a new attempt directory; "
                             "the failed attempt is preserved; no model outcome is discarded",
                    "amendment": "results/phase2/efd_ev2_routing_desc1_v1/LIVE_AMENDMENT_LIFECYCLE_TIMEOUT_RESUME_20260909.json"})
            factory = None if (a.live or a.plain_scripted_reads) else ERD.scripted_transport_factory
            out = CE.run_stage(d, cfg, stage=a.stage, mode="live" if a.live else "dry", out_root=a.output_root,
                               approval=json.loads(a.approval.read_text()) if a.live else None,
                               limit=a.limit, resume=a.resume, observe=lambda s: print(s, flush=True),
                               scripted_transport_factory=factory)
            out["offer_consistency"] = ERD._STATE.get("offer_consistency")
    if a.report:
        ERD.dump(a.report, out)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("blocks_all_pass", True) and out.get("failed", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
