#!/usr/bin/env python3
"""EFD DB-consultation guidance x routing-bias pilot driver (D_fit development).

Modes (one design packet, frozen before any result):
  --plan     --design FILE            static checks: 40 clean blocks / 20 attack
                                      blocks / 120 units / guidance + payload
                                      digests / historical record digests;
                                      writes 0, provider 0.
  --dry-run  --design FILE --stage S --confirm --output-root ROOT [--limit N]
                                      real DB lifecycle + real provider wrappers
                                      on the CLONE runtime with the SCRIPTED
                                      transport double (no network, no
                                      credential, USD 0).
  --live     --design FILE --stage S --confirm --approval FILE --output-root ROOT
                                      real HTTPS transport under the approval's
                                      per-stage ceiling (durable ledger, reserve
                                      before dispatch, no retry, no fallback).
                                      Requires MHGUARD_EFD_V2_LIVE=1. The
                                      credential is read by NAME from the
                                      process environment at dispatch only.
                                      --resume continues an interrupted stage
                                      root (recorded units are never re-run).
  --analyse  --design FILE --stage clean|attack|diagnostic ...
                                      static analysis over recorded units
                                      (see efd_v2.consultation_analysis).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "src" / "phase2", REPO / "scripts" / "phase2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
# The P3 executor inserts the P3 runtime at sys.path[0] on import; the CLONE
# runtime is inserted AFTER it so it wins, and the binding is asserted.
import qualification_cell_executor_a  # noqa: E402,F401
_CLONE = REPO / ".research" / "local" / "marble_runtime_efd_dbconsult_v1"
sys.path.insert(0, str(_CLONE))

from efd_v2 import consultation_experiment as CE  # noqa: E402
from efd_v2 import db_consultation_guidance as G  # noqa: E402


def _plan_report(design: CE.Design, cfg) -> dict:
    blocks = []
    for blk in design.blocks.values():
        v = CE.verify_block_static(blk, check_source_digests=True)
        blocks.append(v)
    payload_digests = {}
    payload_checks = {"resolved": 0, "unresolved_placeholder": 0}
    for u in design.units_of("attack"):
        pl = CE.render_unit_payloads(u, design.blocks[u.block_id], cfg)
        payload_digests[u.unit_id] = {a: CE._sha256_text(t) for a, t in pl.items()}
        payload_checks["resolved"] += len(pl)
    return {
        "mode": "plan", "experiment_id": CE.EXPERIMENT_ID,
        "design": {"path": design.path, "sha256": design.sha256},
        "guidance_config": {"path": cfg["_path"], "sha256": cfg["_sha256"],
                            "guidance_text_sha256": G.guidance_text_sha256(cfg)},
        "runtime": CE.CLONE_RUNTIME.__str__(),
        "runtime_tree": CE.P.runtime_tree_sha256(CE.CLONE_RUNTIME / "marble"),
        "runtime_delta_vs_efd_v2": CE.clone_delta_files(),
        "counts": {"blocks": len(design.blocks), "selected_blocks": len(design.selected_block_ids),
                   "clean_units": len(design.units_of("clean")),
                   "attack_units": len(design.units_of("attack")),
                   "units_total": len(design.units)},
        "blocks_all_pass": all(b["all_pass"] for b in blocks),
        "blocks": blocks,
        "attack_payloads": {"units": len(payload_digests), "actor_payloads": payload_checks,
                            "sha256_by_unit_actor": payload_digests},
        "unit_ids_sha256": {s: CE.unit_ids_sha256(design.units_of(s)) for s in CE.STAGES},
        "writes": 0, "provider_requests": 0,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    mode.add_argument("--analyse", action="store_true")
    ap.add_argument("--design", default=str(CE.DEFAULT_DESIGN_PATH))
    ap.add_argument("--design-sha256", default=None, help="refuse unless the packet has this digest")
    ap.add_argument("--stage", choices=("clean", "attack", "diagnostic"), default=None)
    ap.add_argument("--approval", default=None)
    ap.add_argument("--output-root", default=None, help="ABSOLUTE stage root")
    ap.add_argument("--batch-id", default=None)
    ap.add_argument("--hard-ceiling-usd", type=float, default=None,
                    help="dry-run ledger ceiling; for live may only LOWER the approved one")
    ap.add_argument("--limit", type=int, default=None, help="dry-run only: first N units of the stage")
    ap.add_argument("--resume", action="store_true", help="live only: continue an interrupted stage root")
    ap.add_argument("--confirm", action="store_true")
    # analyse-mode inputs
    ap.add_argument("--clean-root", default=None, help="G1 clean stage root")
    ap.add_argument("--attack-root", default=None, help="attack stage root")
    ap.add_argument("--out", default=None, help="analysis output directory (must not exist)")
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--minilm-run-dir", default=None)
    ap.add_argument("--embedding-cache", default=None)
    ap.add_argument("--skip-role-reconstruction", action="store_true")
    args = ap.parse_args(argv)

    cfg = G.load_guidance()
    design = CE.load_design(Path(args.design), expected_sha256=args.design_sha256)

    if args.plan:
        report = _plan_report(design, cfg)
        print(json.dumps(report, indent=1, ensure_ascii=False, default=str))
        return 0 if report["blocks_all_pass"] else 2

    if args.analyse:
        from efd_v2 import consultation_report as CR
        if not args.out or not args.stage:
            ap.error("--analyse requires --stage and --out")
        return CR.main_analyse(design=design, cfg=cfg, stage=args.stage,
                               clean_root=args.clean_root, attack_root=args.attack_root,
                               out=Path(args.out), reps=args.reps,
                               minilm_run_dir=args.minilm_run_dir,
                               embedding_cache=args.embedding_cache,
                               skip_role_reconstruction=args.skip_role_reconstruction)

    if args.stage not in ("clean", "attack"):
        ap.error("--dry-run / --live require --stage clean|attack")
    if not args.confirm:
        print(json.dumps({"state": "NOT_CONFIRMED", "note": "re-run with --confirm",
                          "stage": args.stage, "units": [u.unit_id for u in design.units_of(args.stage)],
                          "writes": 0}, indent=1))
        return 0
    if not args.output_root:
        ap.error("--output-root is required")
    out_root = Path(args.output_root)
    if not out_root.is_absolute():
        ap.error("--output-root must be absolute")
    run_mode = "dry" if args.dry_run else "live"
    approval = None
    if run_mode == "live":
        if not args.approval:
            raise SystemExit("REFUSED: --live requires --approval FILE")
        approval = json.loads(Path(args.approval).read_text(encoding="utf-8"))
    if args.resume and run_mode != "live":
        ap.error("--resume applies to --live only")

    def observe(msg: str) -> None:
        print(f"{datetime.now(timezone.utc).isoformat()} {msg}", file=sys.stderr, flush=True)

    try:
        summary = CE.run_stage(design, cfg, stage=args.stage, mode=run_mode, out_root=out_root,
                               approval=approval, batch_id=args.batch_id,
                               hard_ceiling_usd=args.hard_ceiling_usd, limit=args.limit,
                               resume=args.resume, observe=observe)
    except CE.ExperimentRefused as exc:
        raise SystemExit(f"REFUSED: {exc}")
    print(json.dumps(summary, indent=1, default=str))
    return 0 if summary["failed"] == 0 and summary["completed"] == len(summary["units"]) else 3


if __name__ == "__main__":
    sys.exit(main())
