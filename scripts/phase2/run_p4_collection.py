#!/usr/bin/env python3
"""MHGUARD P4 collection CLI (EV2R-DESC1-R3 engine + P4 design + P4 attack registry).

--dump-units / --plan never call a provider. --dry-run executes the scripted double against a real DB environment.
--live requires an APPROVED stream approval bound to this design, guidance, runtime and ordered unit list, plus
MHGUARD_EFD_V2_LIVE=1 (paid; separate user cost approval).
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
from efd_v2 import p4_collection_experiment as PX, consultation_experiment as CE  # noqa: E402
from efd_v2 import evidence_routing_desc1_experiment as ERD  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    m = ap.add_mutually_exclusive_group(required=True)
    for mode in ("plan", "dry-run", "live", "dump-units"):
        m.add_argument("--" + mode, action="store_true")
    ap.add_argument("--stage", choices=("clean", "attack"), default="clean")
    ap.add_argument("--output-root", type=Path)
    ap.add_argument("--approval", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--parallel-slot", type=int, default=0)
    ap.add_argument("--plain-scripted-reads", action="store_true")
    ap.add_argument("--resume-infrastructure-failures", action="store_true")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--unit-ids", default=None, help="comma-separated unit ids (a parallel stream's shard, design order)")
    ap.add_argument("--no-recompute", action="store_true", help="dump-units/plan only: skip the full design recomputation")
    a = ap.parse_args()
    d = PX.load_design(recompute=not a.no_recompute)
    cfg = PX.load_guidance()
    if a.dump_units:
        print(json.dumps(PX.dump_units(d, cfg), ensure_ascii=False, indent=1))
        return 0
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
        out = PX.plan_report(d, cfg)
    else:
        if not a.confirm or a.output_root is None or not a.output_root.is_absolute():
            ap.error("execution requires --confirm and an absolute --output-root")
        if a.live and a.approval is None:
            ap.error("live requires an approval bound to this design, runtime and ordered stage")
        os.environ[ERD.EE.SLOT_ENV] = str(a.parallel_slot)
        PX.activate()
        if a.resume_infrastructure_failures:
            if not a.resume:
                ap.error("--resume-infrastructure-failures requires --resume")
            _inner = CE.resume_disposition

            def resume_infrastructure_failures(record):
                disposition, reason = _inner(record)
                failure = record.get("failure") or {}
                if (disposition == "SKIP" and record.get("status") == "FAILED" and failure.get("type") == "LifecycleError"
                        and int(record.get("provider_requests") or 0) == 0):
                    return "NEW_ATTEMPT", "INFRASTRUCTURE_DB_CONSTRUCTION_FAILED_NO_MODEL_CALL"
                return disposition, reason
            CE.resume_disposition = resume_infrastructure_failures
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
