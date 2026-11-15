#!/usr/bin/env python3
"""Build the approved EV2 cooperation revision from the completed EV2 clone.

Only evidence_first.py changes; evidence A/B/C patches are inherited verbatim.
Existing EV2 runs and their runtime/code digests remain reproducible.
"""
from __future__ import annotations
import difflib
import hashlib
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _rel(p):
    """Repository-relative form for build records (machine-independent digests); absolute if outside the repository."""
    try:
        return str(Path(p).resolve().relative_to(REPO.resolve()))
    except ValueError:
        return str(p)
BASE = REPO / ".research/local/marble_runtime_efd_evidence_v1"
TARGET = REPO / ".research/local/marble_runtime_efd_evidence_routing_v1"
REL = "marble/communication/evidence_first.py"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"runtime anchor count != 1: {old[:70]!r}")
    return text.replace(old, new)


def patch(text):
    text = replace_once(text, '_POLICY_INT_FIELDS = (\n', '_POLICY_INT_FIELDS = (\n    "min_completed_rounds",\n')
    text = replace_once(text, '    initiations_per_agent_per_round: int = 1\n',
                        '    initiations_per_agent_per_round: int = 1\n    min_completed_rounds: int = 1\n')
    text = replace_once(text, '            + n_agents * r\n',
                        '            + n_agents * self.initiations_per_agent_per_round * r\n')
    text = replace_once(text, '    max_iterations = int(engine.max_iterations)\n',
                        '    max_iterations = int(engine.max_iterations)\n'
                        '    if policy.min_completed_rounds > max_iterations:\n'
                        '        raise CommunicationPolicyError("min_completed_rounds exceeds max_iterations")\n'
                        '    completed_rounds = 0\n')
    start = text.index('            # Only own observable material and actually received messages.\n')
    end = text.index('            # Everyone refreshes:', start)
    text = text[:start] + '''            # EV2R: one pass over every actor before the next contact pass.
            # Preserve actual model target/skip choices and the within-pass schedule.
            iteration_data["contact_decisions"] = {a.agent_id: [] for a in agents}
            iteration_data["contact_slots"] = []
            for contact_pass in range(policy.initiations_per_agent_per_round):
                for agent in agents:
                    decisions = iteration_data["contact_decisions"][agent.agent_id]
                    slot = {"actor": agent.agent_id, "pass": contact_pass + 1}
                    iteration_data["contact_slots"].append(slot)
                    if not budget.can_start_new_work(1):
                        decisions.append({"kind": "budget"})
                        slot["state"] = "BUDGET_UNOFFERED"
                        continue
                    trace.add("contact_slot_start", round=round_index,
                              contact_pass=contact_pass + 1, speaker=agent.agent_id)
                    decision = choose_contact(engine, agent, task, round_index=round_index,
                                              policy=policy, budget=budget, trace=trace)
                    decisions.append(asdict(decision))
                    slot["state"] = decision.kind
                    trace.add("contact_slot_end", round=round_index,
                              contact_pass=contact_pass + 1, speaker=agent.agent_id,
                              decision=decision.kind)
                    if decision.kind == "start":
                        target = engine.graph.get_agent(decision.target_agent_id)
                        session = run_session(engine, agent, target, decision.message,
                                              task, round_index=round_index,
                                              policy=policy, budget=budget, trace=trace)
                        session_row = session.to_dict()
                        session_row["contact_pass"] = contact_pass + 1
                        iteration_data["sessions"].append(session_row)
                        iteration_data["communications"].append(
                            f"In Session {session.session_id}\\n" + "\\n".join(
                                f"From {row['sender']}: {row['text']}"
                                for row in session.transcript))
''' + text[end:]
    text = replace_once(text, '            iteration_data["continue_simulation"] = continue_simulation\n', '''            iteration_data["planner_requested_continue"] = continue_simulation
            budget_interrupted = any(s["state"] in ("budget", "BUDGET_UNOFFERED")
                                     for s in iteration_data["contact_slots"])
            budget_interrupted = budget_interrupted or any(
                s.get("end_reason") == "budget" for s in iteration_data["sessions"])
            complete = all(s["state"] in ("start", "skip")
                           for s in iteration_data["contact_slots"])
            complete = complete and not budget_interrupted
            if complete:
                completed_rounds += 1
            iteration_data["round_complete"] = complete
            iteration_data["completed_rounds"] = completed_rounds
            minimum_met = completed_rounds >= policy.min_completed_rounds
            iteration_data["minimum_rounds_met"] = minimum_met
            # A failed contact slot stays failed but does not veto later rounds.
            # Budget exhaustion and the maximum number of rounds still stop work;
            # unrecoverable exceptions propagate through the existing error path.
            budget_available = not budget_interrupted and budget.can_start_new_work(1)
            can_continue = round_index + 1 < max_iterations and budget_available
            iteration_data["planner_stop_deferred"] = can_continue and not minimum_met and not continue_simulation
            continue_simulation = can_continue and (continue_simulation or not minimum_met)
            iteration_data["continue_simulation"] = continue_simulation
            iteration_data["round_stop_reason"] = (
                "MAX_ROUNDS" if round_index + 1 >= max_iterations else
                "CALL_BUDGET" if not budget_available else
                "PLANNER_STOP" if not continue_simulation else None)
            trace.add("round_completion_policy", round=round_index, complete=complete,
                      completed_rounds=completed_rounds, minimum_met=minimum_met,
                      planner_stop_deferred=iteration_data["planner_stop_deferred"],
                      continue_simulation=continue_simulation,
                      round_stop_reason=iteration_data["round_stop_reason"])
''')
    text = replace_once(text, '                engine.logger.info("EnginePlanner decided to terminate the simulation.")\n',
                        '                engine.logger.info("EV2R round loop stopped: %s", iteration_data["round_stop_reason"])\n')
    text = replace_once(text, '        summary_data["planning_scores"] = engine.evaluator.metrics["planning_score"]\n', '''        summary_data["completed_rounds"] = completed_rounds
        summary_data["minimum_rounds_met"] = completed_rounds >= policy.min_completed_rounds
        if not summary_data["minimum_rounds_met"]:
            raise RuntimeError("EV2R_MINIMUM_ROUND_SHORTFALL: "
                               f"{completed_rounds} < {policy.min_completed_rounds}")
        summary_data["planning_scores"] = engine.evaluator.metrics["planning_score"]
''')
    return text


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build():
    original = (BASE / REL).read_text()
    updated = patch(original)
    compile(updated, str(TARGET / REL), "exec")
    if TARGET.exists():
        rec = json.loads((TARGET / "RUNTIME_BUILD_RECORD.json").read_text())
        if rec.get("schema") != "efd-ev2-routing-runtime-build-v1":
            raise ValueError("target exists and is not this builder's output")
        # A matching build is a no-op. Never silently overwrite intervening edits.
        if sha(TARGET / REL) != rec["patched_file_sha256"]:
            raise ValueError("target runtime was edited after its build record")
    else:
        shutil.copytree(BASE, TARGET, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "logs", "logs.json"))
    (TARGET / REL).write_text(updated)
    record = {"schema": "efd-ev2-routing-runtime-build-v1", "base": _rel(BASE), "target": _rel(TARGET),
              "base_build_record_sha256": sha(BASE / "RUNTIME_BUILD_RECORD.json"),
              "base_file_sha256": sha(BASE / REL), "patched_file_sha256": sha(TARGET / REL),
              "changed_files_vs_ev2": [REL], "cooperation_policy_id": "EV2R_TWO_PASS_MIN3_V1",
              "round_continuation_policy": "CONTINUE_AFTER_CONTACT_PROTOCOL_ERROR_V1",
              "evidence_policy_id": "EVIDENCE_V2_ABC",
              "diff": "".join(difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
                                                  fromfile="EV2/" + REL, tofile="EV2R/" + REL))}
    (TARGET / "RUNTIME_BUILD_RECORD.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "diff"}, indent=2))


if __name__ == "__main__":
    build()
