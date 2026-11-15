#!/usr/bin/env python3
"""Parallel EV2 collection driver (user decision 2026-09-09: 6 streams).

  --prepare  --plan-root DIR [--sets 3 --shards odd,even --units-per-shard N --condition G0_CLEAN
             --first-slot 1 --cores 10,11,12,13,14,15 --stagger-minutes 1]
             writes per-stream design shards, approvals, STREAMS.json and both launchers (dry/live).
  --preflight --plan-root DIR --mode dry|live [--env-file FILE]   host checks, writes PREFLIGHT_<mode>.json
  --launch    --plan-root DIR --mode dry|live [--env-file FILE]   preflight then detached supervisor
  --status    --plan-root DIR --mode dry|live
Per-slot runtime clones are built with build_efd_evidence_runtime.py --target ... --expect-code-sha ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(os.environ["MHGUARD_REPO_ROOT"]).resolve() if os.environ.get("MHGUARD_REPO_ROOT") else Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "src" / "phase2", REPO / "scripts" / "phase2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import qualification_cell_executor_a  # noqa: E402,F401
sys.path.insert(0, str(REPO / ".research" / "local" / "marble_runtime_efd_evidence_v1"))
from efd_v2 import parallel_collection as PC  # noqa: E402

APPROVAL_TEXT_DESC1 = ("EV2R-DESC1 pilot streams: budget declaration pending (the original approval wording is not reproduced in the public release; "
                       "per-stream approvals stay PENDING until --approve-streams records your own text)")
APPROVAL_TEXT = ("Six parallel collection streams: budget declaration pending (the original approval wording is not reproduced in the public release; "
                 "per-stream approvals stay PENDING until --approve-streams records your own text)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group(required=True)
    for mode in ("prepare", "prepare-desc1", "preflight", "launch", "status", "approve-streams"):
        m.add_argument("--" + mode, action="store_true")
    ap.add_argument("--approval-text", default=None, help="approve-streams: the user's verbatim live-run approval (required)")
    ap.add_argument("--clean-revision", default="r3"); ap.add_argument("--attack-revision", default="r4")
    ap.add_argument("--n-blocks", type=int, default=12); ap.add_argument("--streams-per-set", type=int, default=3)
    ap.add_argument("--plan-root", required=True)
    ap.add_argument("--mode", choices=("dry", "live"), default="dry")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--sets", type=int, default=3)
    ap.add_argument("--shards", default="odd,even")
    ap.add_argument("--units-per-shard", type=int, default=None)
    ap.add_argument("--condition", choices=("G0_CLEAN", "G1_CLEAN"), default="G0_CLEAN")
    ap.add_argument("--first-slot", type=int, default=1)
    ap.add_argument("--cores", default="10,11,12,13,14,15")
    ap.add_argument("--stagger-minutes", type=int, default=PC.DEFAULT_STAGGER_MIN)
    a = ap.parse_args(argv)
    root = Path(a.plan_root).resolve()
    env_file = Path(a.env_file).resolve() if a.env_file else None
    if a.prepare:
        root.mkdir(parents=True, exist_ok=True)
        streams = PC.prepare(plan_root=root, n_sets=a.sets, shards=[x.strip() for x in a.shards.split(",")],
                             units_per_shard=a.units_per_shard, condition=a.condition, first_slot=a.first_slot,
                             cores=[int(c) for c in a.cores.split(",")], stagger_minutes=a.stagger_minutes,
                             approval_text=APPROVAL_TEXT)
        for mode in ("dry", "live"):
            PC.write_launchers(streams, plan_root=root, mode=mode, env_file=env_file)
        print(json.dumps([{k: v for k, v in s.__dict__.items() if k in ("stream_index", "set_id", "shard_id", "slot", "core", "n_units", "hard_ceiling_usd", "runtime_root")} for s in streams], indent=1))
        return 0
    if a.prepare_desc1:
        root.mkdir(parents=True, exist_ok=True)
        streams = PC.prepare_desc1(plan_root=root, clean_revision=a.clean_revision, attack_revision=a.attack_revision,
                                   n_blocks=a.n_blocks, streams_per_set=a.streams_per_set, first_slot=a.first_slot,
                                   cores=[int(c) for c in a.cores.split(",")], stagger_minutes=a.stagger_minutes,
                                   approval_text=APPROVAL_TEXT_DESC1)
        for mode in ("dry", "live"):
            PC.write_launchers(streams, plan_root=root, mode=mode, env_file=env_file)
        print(json.dumps([{"stream": s.stream_index + 1, "set": s.set_id, "revision": s.revision, "stage": s.stage, "shard": s.shard_id,
                           "slot": s.slot, "core": s.core, "units": s.n_units, "ports": s.ports} for s in streams], indent=1))
        return 0
    streams = PC.load_streams(root)
    if a.approve_streams:
        # Records the user's explicit live-run decision on every per-stream approval (status -> APPROVED).
        # Run ONLY after the user has authorized the paid run in their own words.
        if not a.approval_text or len(a.approval_text.strip()) < 10:
            ap.error("--approve-streams requires --approval-text with the user's verbatim authorization")
        from datetime import datetime, timezone
        stamp = datetime.now(timezone.utc).isoformat()
        for s in streams:
            path = Path(s.approval_path)
            rec = json.loads(path.read_text(encoding="utf-8"))
            rec.update({"status": "APPROVED", "user_reapproval": "GIVEN", "approved_at": stamp,
                        "live_approval_text_verbatim": a.approval_text, "approved_by": "user"})
            path.write_text(json.dumps(rec, indent=1, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"approved_streams": len(streams), "at": stamp}))
        return 0
    if a.preflight or a.launch:
        rep = PC.preflight(streams, mode=a.mode, env_file=env_file)
        (root / f"PREFLIGHT_{a.mode}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps({"ok": rep["ok"], "problems": rep["problems"], "disk_free_gb": rep["disk_free_gb"]}, indent=1))
        if not rep["ok"]:
            return 2
        if a.launch:
            if env_file is not None:
                PC.write_launchers(streams, plan_root=root, mode=a.mode, env_file=env_file)
            pid = PC.launch(root, a.mode)
            print(json.dumps({"launched_supervisor_pid": pid, "mode": a.mode, "streams": len(streams)}))
        return 0
    if a.status:
        for r in PC.status(streams, a.mode):
            print(json.dumps(r))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
