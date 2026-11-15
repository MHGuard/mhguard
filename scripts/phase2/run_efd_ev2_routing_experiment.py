#!/usr/bin/env python3
"""EV2R combined revision CLI. --prepare creates the60-unit design, not a live approval."""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for p in (REPO / "src", REPO / "src/phase2", REPO / "scripts/phase2"):
    sys.path.insert(0, str(p))
import qualification_cell_executor_a
sys.path.insert(0, str(REPO / ".research/local/marble_runtime_efd_evidence_routing_v1"))
from efd_v2 import evidence_routing_experiment as ER, consultation_experiment as CE


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    m = ap.add_mutually_exclusive_group(required=True)
    for mode in ("prepare", "plan", "dry-run", "live"):
        m.add_argument("--" + mode, action="store_true")
    ap.add_argument("--stage", choices=("clean", "attack"), default="clean")
    ap.add_argument("--output-root", type=Path)
    ap.add_argument("--approval", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--parallel-slot", type=int, default=0)
    ap.add_argument("--report", type=Path)
    a = ap.parse_args()
    if a.prepare:
        out = ER.prepare()
    else:
        d, cfg = ER.load_design(), ER.load_guidance()
        if a.plan:
            out = ER.plan_report(d, cfg)
        else:
            if not a.confirm or a.output_root is None or not a.output_root.is_absolute():
                ap.error("execution requires --confirm and an absolute --output-root")
            if a.live and a.approval is None:
                ap.error("live requires an approval bound to this new design, runtime and ordered stage")
            os.environ[ER.EE.SLOT_ENV] = str(a.parallel_slot)
            ER.activate()
            out = CE.run_stage(d, cfg, stage=a.stage, mode="live" if a.live else "dry", out_root=a.output_root,
                               approval=json.loads(a.approval.read_text()) if a.live else None,
                               limit=a.limit, resume=a.resume, observe=lambda s: print(s, flush=True))
    if a.report:
        ER.dump(a.report, out)
    print(json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("blocks_all_pass", True) and out.get("failed", 0) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
