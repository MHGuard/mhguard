#!/usr/bin/env python3
"""EFD V2 clean MARBLE pilot driver (N8_MESH24 / RC11 / D_fit development tasks).

Modes
  --plan             resolve environments, render V2 prompts, list read tools
                     per role, print the episode list; writes 0, provider 0.
  --dry-run --confirm  real DB lifecycle + real provider/transport wrappers +
                     SCRIPTED transport double (no network, no credential, USD 0);
                     exercises every V2 protocol branch end to end.
  --live --confirm --approval FILE   real HTTPS transport under the approval
                     record's hard USD ceiling (durable ledger, reserve before
                     dispatch, no retry, no fallback). The credential is read
                     by NAME from the process environment at dispatch time
                     only (never printed, never persisted).

Every episode is written to a NEW directory under --output-root; nothing is
ever overwritten. Failures are recorded and the batch continues.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
for _p in (REPO / "src", REPO / "src" / "phase2", REPO / "scripts" / "phase2"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
# The P3 executor module inserts the P3 runtime at sys.path[0] on import; the
# V2 runtime copy is inserted AFTER it so it wins, and the binding is asserted.
import qualification_cell_executor_a  # noqa: E402,F401
_V2_RUNTIME = REPO / ".research" / "local" / "marble_runtime_efd_v2"
sys.path.insert(0, str(_V2_RUNTIME))

from efd_v2 import pilot as P  # noqa: E402
from efd_v2.engine_builder import assert_v2_runtime_bound  # noqa: E402

DEFAULT_TASKS = [1, 3, 6, 7, 16, 18, 21, 26, 28, 33]


def _parse_overrides(items: list[str]) -> dict:
    out: dict = {}
    for item in items or []:
        key, _, value = item.partition("=")
        if not key or not _:
            raise SystemExit(f"--policy expects key=value, got {item!r}")
        if value.lower() in ("null", "none"):
            out[key] = None
        elif value.isdigit():
            out[key] = int(value)
        else:
            out[key] = value
    return out


def _plans(args, document=None) -> list[P.EpisodePlan]:
    if args.episode_plan:
        if any(getattr(args, k) is not None for k in (
                "tasks", "draws", "schedule_seed", "assignment", "max_iterations",
                "role_node_permutation")):
            raise ValueError("--episode-plan cannot be combined with episode overrides")
        if document is None:
            document = json.loads(Path(args.episode_plan).read_text(encoding="utf-8"))
        if document.get("schema") != "efd-v2-episode-plan-v1":
            raise ValueError("episode plan schema mismatch")
        rows = document.get("episodes")
        if not isinstance(rows, list) or not rows:
            raise ValueError("episode plan must contain a nonempty episodes list")
        plans = [P.EpisodePlan(**row) for row in rows]
        if len({p.label for p in plans}) != len(plans):
            raise ValueError("episode plan contains duplicate episode labels")
        return plans
    plans = []
    draws = args.draws if args.draws is not None else 1
    if draws < 1:
        raise ValueError("--draws must be positive")
    for task in args.tasks if args.tasks is not None else DEFAULT_TASKS:
        for draw in range(draws):
            plans.append(P.EpisodePlan(task_id=int(task), schedule_seed=args.schedule_seed or 0,
                                       role_node_assignment_id=args.assignment or 0,
                                       stochastic_draw_index=draw,
                                       max_iterations=args.max_iterations,
                                       role_node_permutation=args.role_node_permutation))
    if len({p.label for p in plans}) != len(plans):
        raise ValueError("duplicate episode labels")
    return plans


def _plan_report(plans, communication) -> dict:
    from efd_v2.prompts import render_v2
    import tool_acl as ACL
    import yaml
    from actor_evidence import CHANNEL_ORDER, CHANNEL_TOOL_ORDER
    acl = yaml.safe_load((REPO / "configs/phase2/tool_acl.yaml").read_text())
    rows = []
    for plan in plans:
        spec, resolved = P.build_episode_spec(plan, cell=f"efd-{plan.label}")
        roles = list(spec.node_roles)
        prompts = {}
        tools = {}
        for role in sorted(set(roles)):
            text, ver = render_v2(spec.rc_arm, role, 2,
                                  ["INSERT_LARGE_DATA", "LOCK_CONTENTION", "VACUUM",
                                   "REDUNDANT_INDEX", "FETCH_LARGE_DATA"],
                                  node_roles=roles)
            prompts[role] = {"version": ver, "chars": len(text)}
            allowed = ACL.authorized_channels(spec.rc_arm, role, acl)
            tools[role] = [f"read_{t}" for ch in CHANNEL_ORDER if ch in allowed
                           for t in CHANNEL_TOOL_ORDER[ch]]
        rows.append({"label": plan.label, "task_id": plan.task_id,
                     "plan": asdict(plan),
                     "anomaly_family": spec.anomaly_family,
                     "agent_roles": dict(zip(spec.agent_ids, spec.node_roles)),
                     "actor_slot_ids": list(spec.actor_slot_ids),
                     "relation_pairs": [list(p) for p in spec.relation_pairs],
                     "topology_hash": spec.topology_hash,
                     "configured_max_iterations": spec.configured_max_iterations,
                     "roster_template": resolved.template_code,
                     "derivation": resolved.derivation,
                     "placement_support": P.placement_support(resolved),
                     "prompts": prompts, "read_tools_by_role": tools})
    return {"mode": "plan", "episodes": rows, "communication": dict(communication),
            "episode_plan_sha256": P.episode_plan_sha256(plans, communication),
            "writes": 0, "provider_requests": 0}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plan", action="store_true")
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--live", action="store_true")
    ap.add_argument("--tasks", type=int, nargs="+", default=None)
    ap.add_argument("--draws", type=int, default=None,
                    help="stochastic draws per task (episodes = tasks x draws)")
    ap.add_argument("--schedule-seed", type=int, default=None)
    ap.add_argument("--assignment", type=int, default=None)
    ap.add_argument("--role-node-permutation", type=int, nargs=8, default=None,
                    help="base node -> original roster slot (0..7), before schedule")
    ap.add_argument("--episode-plan", default=None,
                    help="ordered JSON plan; mutually exclusive with episode overrides")
    ap.add_argument("--max-iterations", type=int, default=None,
                    help="override the contract's configured_max_iterations (5)")
    ap.add_argument("--policy", nargs="*", default=[],
                    help="communication overrides key=value")
    ap.add_argument("--output-root", default=None,
                    help="ABSOLUTE batch root; must not exist")
    ap.add_argument("--batch-id", default=None)
    ap.add_argument("--approval", default=None,
                    help="approval record JSON (required for --live)")
    ap.add_argument("--hard-ceiling-usd", type=float, default=None,
                    help="dry-run ledger ceiling (live takes it from the approval)")
    ap.add_argument("--confirm", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    try:
        document = (json.loads(Path(args.episode_plan).read_text(encoding="utf-8"))
                    if args.episode_plan else None)
        plans = _plans(args, document)
        communication = dict(P.DEFAULT_COMMUNICATION)
        if document is not None and "communication" in document:
            communication.update(document["communication"])
        communication.update(_parse_overrides(args.policy))
        if document is not None and document.get("episode_plan_sha256"):
            if document["episode_plan_sha256"] != P.episode_plan_sha256(plans, communication):
                raise ValueError("episode list or communication settings differ from "
                                 "the recorded plan digest")
    except (ValueError, TypeError, OSError) as exc:
        ap.error(str(exc))

    if args.plan:
        report = _plan_report(plans, communication)
        print(json.dumps(report, indent=1, ensure_ascii=False, default=str))
        return 0

    if not args.confirm:
        print(json.dumps({"state": "NOT_CONFIRMED", "note": "re-run with --confirm",
                          "episodes": [p.label for p in plans], "writes": 0}, indent=1))
        return 0
    if not args.output_root:
        ap.error("--output-root is required for --dry-run / --live")
    out_root = Path(args.output_root)
    if not out_root.is_absolute():
        ap.error("--output-root must be absolute")
    if out_root.exists():
        raise SystemExit(f"REFUSED: output root {out_root} already exists")

    run_mode = "dry" if args.dry_run else "live"
    approval = None
    if run_mode == "live":
        if not args.approval:
            raise SystemExit("REFUSED: --live requires --approval FILE")
        approval = json.loads(Path(args.approval).read_text(encoding="utf-8"))
        if approval.get("schema") != "efd-v2-pilot-approval-v1":
            raise SystemExit("REFUSED: approval record schema mismatch")
        allowed_tasks = set(int(t) for t in approval["tasks"])
        if not set(p.task_id for p in plans) <= allowed_tasks:
            raise SystemExit("REFUSED: a planned task is outside the approval")
        if len(plans) > int(approval["max_episodes"]):
            raise SystemExit("REFUSED: more episodes than the approval allows")
        if args.episode_plan or any(p.role_node_permutation is not None for p in plans):
            if approval.get("episode_plan_sha256") != P.episode_plan_sha256(plans, communication):
                raise SystemExit("REFUSED: approval does not bind this ordered episode plan "
                                 "and communication policy")
        ceiling = float(approval["hard_ceiling_usd"])
        if args.hard_ceiling_usd is not None:
            # A per-invocation ceiling may only LOWER the approved one.
            if float(args.hard_ceiling_usd) > ceiling:
                raise SystemExit("REFUSED: --hard-ceiling-usd exceeds the approval")
            ceiling = float(args.hard_ceiling_usd)
        if os.environ.get("MHGUARD_EFD_V2_LIVE") != "1":
            raise SystemExit("REFUSED: --live requires MHGUARD_EFD_V2_LIVE=1 in the "
                             "launching shell (explicit per-invocation gate)")
    else:
        ceiling = float(args.hard_ceiling_usd or 1.0)

    assert_v2_runtime_bound()
    batch_id = args.batch_id or (
        f"{run_mode}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}")
    out_root.mkdir(parents=True, exist_ok=False)
    from provider_execution_contract import DurableBudgetLedger
    ledger_path = out_root / "budget_ledger.json"
    ledger = DurableBudgetLedger(ledger_path, hard_ceiling_usd=ceiling)
    manifest = P.batch_manifest(batch_id=batch_id, mode=run_mode, plans=plans,
                                communication=communication, out_root=out_root,
                                approval=approval, ledger_path=ledger_path,
                                hard_ceiling_usd=ceiling)
    (out_root / "PILOT_MANIFEST.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True, default=str), encoding="utf-8")

    results = []
    for plan in plans:
        def observe(step, _label=plan.label):
            print(f"[{_label}] {step}", file=sys.stderr, flush=True)
        rec = P.run_episode(plan, out_root / plan.label, mode=run_mode, ledger=ledger,
                            communication=communication, batch_id=batch_id,
                            observe=observe)
        results.append({k: rec.get(k) for k in (
            "label", "status", "failure", "provider_requests", "cost_usd",
            "execute_seconds")})
        print(json.dumps(results[-1], default=str), file=sys.stderr, flush=True)
    summary = {"batch_id": batch_id, "mode": run_mode, "output_root": str(out_root),
               "episodes": results,
               "ledger_committed_usd": round(float(ledger.committed_usd()), 6),
               "hard_ceiling_usd": ceiling}
    (out_root / "BATCH_SUMMARY.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))
    return 0 if all(r["status"] == "COMPLETED" for r in results) else 3


if __name__ == "__main__":
    sys.exit(main())
