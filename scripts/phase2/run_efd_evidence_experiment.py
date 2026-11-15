#!/usr/bin/env python3
"""EFD evidence-design v2 (EVIDENCE_V2_ABC) driver: 40 G1 clean episodes on
the evidence-v2 runtime clone.

  --plan     --design FILE                      static checks, writes 0, provider 0
  --dry-run  --design FILE --confirm --output-root ROOT [--limit N]
                                                real DB lifecycle + real hooks + scripted
                                                transport double (no network, USD 0)
  --live     --design FILE --confirm --approval FILE --output-root ROOT [--resume]
                                                real HTTPS transport under the approval's
                                                ceiling; requires MHGUARD_EFD_V2_LIVE=1;
                                                the credential is read by NAME at dispatch
Everything runs through efd_v2.consultation_experiment activated with the v2
identity (efd_v2.evidence_experiment.activate).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
import os
from pathlib import Path

REPO = Path(os.environ["MHGUARD_REPO_ROOT"]).resolve() if os.environ.get("MHGUARD_REPO_ROOT") else Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "src" / "phase2", REPO / "scripts" / "phase2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import qualification_cell_executor_a  # noqa: E402,F401  (P3 runtime first; the clone wins below)
# --runtime-root selects a per-slot clone (byte-identical *.py); it must win on sys.path BEFORE efd_v2 imports
_rt = None
for _i, _a in enumerate(sys.argv):
    if _a == "--runtime-root" and _i + 1 < len(sys.argv):
        _rt = sys.argv[_i + 1]
    elif _a.startswith("--runtime-root="):
        _rt = _a.split("=", 1)[1]
if _rt:
    os.environ["MHGUARD_EVIDENCE_RUNTIME"] = str(Path(_rt).resolve())
_CLONE = Path(os.environ.get("MHGUARD_EVIDENCE_RUNTIME") or (REPO / ".research" / "local" / "marble_runtime_efd_evidence_v1"))
sys.path.insert(0, str(_CLONE))

from efd_v2 import consultation_experiment as CE  # noqa: E402
from efd_v2 import evidence_experiment as EE  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    ap.add_argument("--design", default=str(EE.DEFAULT_DESIGN_PATH_V2))
    ap.add_argument("--design-sha256", default=None)
    ap.add_argument("--approval", default=None)
    ap.add_argument("--output-root", default=None, help="ABSOLUTE stage root")
    ap.add_argument("--batch-id", default=None)
    ap.add_argument("--hard-ceiling-usd", type=float, default=None,
                    help="dry-run ledger ceiling; for live may only LOWER the approved one")
    ap.add_argument("--limit", type=int, default=None, help="dry-run only: first N units")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--runtime-root", default=None, help="per-slot runtime clone (byte-identical *.py); read before imports")
    ap.add_argument("--parallel-slot", type=int, default=None,
                    help="per-run loopback ports + compose project (0..20); default env MHGUARD_EVIDENCE_SLOT or 0")
    args = ap.parse_args(argv)

    if args.parallel_slot is not None:
        os.environ[EE.SLOT_ENV] = str(args.parallel_slot)
    EE.activate()
    cfg = EE.load_guidance_v2()
    design = EE.load_design_v2(Path(args.design), expected_sha256=args.design_sha256)
    if args.plan:
        rep = EE.plan_report(design, cfg)
        print(json.dumps(rep, indent=1, default=str))
        return 0 if rep["blocks_all_pass"] else 2
    if not args.confirm:
        ap.error("--dry-run / --live require --confirm")
    if not args.output_root or not Path(args.output_root).is_absolute():
        ap.error("--output-root must be an ABSOLUTE path")
    run_mode = "dry" if args.dry_run else "live"
    approval = None
    if run_mode == "live":
        if not args.approval:
            raise SystemExit("REFUSED: --live requires --approval FILE")
        approval = json.loads(Path(args.approval).read_text(encoding="utf-8"))
    out_root = Path(args.output_root)

    def observe(step: str) -> None:
        print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {step}", flush=True)

    try:
        summary = CE.run_stage(design, cfg, stage="clean", mode=run_mode, out_root=out_root,
                               approval=approval, batch_id=args.batch_id,
                               hard_ceiling_usd=args.hard_ceiling_usd, limit=args.limit,
                               resume=args.resume, observe=observe)
    except (CE.ExperimentRefused, EE.EvidenceExperimentRefused) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 3
    print(json.dumps({k: summary[k] for k in ("batch_id", "mode", "stage", "completed", "failed",
                                              "ledger_committed_usd", "hard_ceiling_usd", "output_root")},
                     indent=1))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
