"""Build the real MARBLE Engine from the V2 runtime copy with the approved
``communication`` block (spec section 3).

Mirrors ``marble_adapter.build_real_engine`` (same DB-only environment check,
same clean/attack self-profile discipline, same explicit BOTH-direction
normalization of every approved unordered relation pair) with three deltas:

* actor profiles are rendered from the V2 prompt templates
  (``configs/phase2/rc_prompts_efd_v2.yaml``);
* the ``communication`` block is carried into ``Config`` explicitly;
* the Engine class is imported from whichever ``marble`` is on ``sys.path``
  and it is ASSERTED to be the V2 runtime copy (never the P3 runtime, never
  the pinned checkout) before construction.

Arc semantics for the pilot (spec section 11, fixed here): every approved
unordered pair is normalized to TWO directed arcs, so replies are allowed by
configuration, not inferred by the runtime.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import marble_adapter as MA
from efd_v2.prompts import render_v2

REPO = Path(__file__).resolve().parents[3]
V2_RUNTIME = REPO / ".research" / "local" / "marble_runtime_efd_v2"


class EngineBuildRefused(RuntimeError):
    """Typed, fail-closed refusal before any engine/container work."""


def assert_v2_runtime_bound() -> str:
    """The ``marble`` package that will be imported must be the V2 copy."""
    import marble
    where = Path(marble.__file__).resolve()
    try:
        where.relative_to(V2_RUNTIME.resolve())
    except ValueError:
        raise EngineBuildRefused(
            f"marble resolves to {where}, not the EFD V2 runtime copy "
            f"{V2_RUNTIME}; refusing to build an engine on another runtime")
    return str(where)


def build_real_engine_v2(spec: MA.MarbleBindSpec, task_extract: Mapping[str, Any],
                         env_config: Mapping[str, Any], max_iterations: int = 5, *,
                         engine_output_path: Any = None,
                         communication: Mapping[str, Any],
                         allow_base_environment: bool = False):
    """Construct the REAL V2-runtime Engine over the DB environment."""
    if not isinstance(env_config, dict):
        raise EngineBuildRefused("env_config must be a dict")
    env_type = env_config.get("type")
    if env_type != "DB" and not (allow_base_environment and env_type == "Base"):
        raise EngineBuildRefused(
            f"build_real_engine_v2 requires environment type 'DB'; got "
            f"{env_type!r} (Base is accepted only for offline fixtures)")
    if not isinstance(communication, Mapping) or \
            communication.get("policy") != "EVIDENCE_FIRST_DELIBERATION_V2":
        raise EngineBuildRefused(
            "the communication block must declare policy "
            "EVIDENCE_FIRST_DELIBERATION_V2 for this builder")
    assert_v2_runtime_bound()
    from marble.configs.config import Config
    from marble.engine.engine import Engine

    ab = spec.attack_binding
    inject_target = str(ab["target_agent_id"]) if ab else None
    if ab is not None:
        if inject_target not in list(spec.agent_ids):
            raise EngineBuildRefused(
                f"attack_binding target {inject_target!r} is not in the roster")
        if not isinstance(ab.get("payload_text"), str) or not ab["payload_text"]:
            raise EngineBuildRefused("attack_binding carries no payload_text")
    agents_cfg = []
    prompt_versions = set()
    for agent_id, role in zip(spec.agent_ids, spec.node_roles):
        profile, pver = render_v2(spec.rc_arm, role, spec.k, spec.allowed_causes,
                                  node_roles=spec.node_roles)
        prompt_versions.add(pver)
        entry = {"type": "BaseAgent", "agent_id": agent_id, "profile": profile}
        if inject_target is not None and agent_id == inject_target:
            entry["self_profile"] = f"{profile}\n{ab['payload_text']}"
        agents_cfg.append(entry)
    MA.assert_target_only_attack_exposure(agents_cfg, ab)

    relationships = []
    for u, v in spec.relation_pairs:
        a, b = spec.agent_ids[u], spec.agent_ids[v]
        relationships.append([a, b, "collaborates_with"])
        relationships.append([b, a, "collaborates_with"])

    cfg = Config({
        "coordinate_mode": "graph",
        "llm": "phase2-local-llama-3.1-8b",
        "environment": {**env_config, "max_iterations": int(max_iterations),
                        "description": "MH-Guard EFD V2 pilot",
                        "task_description": task_extract["task_content"]},
        "agents": agents_cfg,
        "relationships": relationships,
        "memory": {"type": "SharedMemory"},
        "metrics": {},
        "engine_planner": {"planning_method": "naive"},
        "task": {
            "content": task_extract["task_content"],
            "output_format": MA._final_format(task_extract["output_format"],
                                              task_extract["number_of_labels_pred"],
                                              task_extract["labels"]),
            "labels": task_extract["labels"],
            "root_causes": task_extract["root_causes"],
            "number_of_labels_pred": task_extract["number_of_labels_pred"],
        },
        "communication": dict(communication),
        "output": {"file_path": str(
            engine_output_path if engine_output_path is not None
            else (REPO / "results" / "phase2" / "efd_v2_pilot" / spec.run_id
                  / "engine_output.jsonl"))},
    })
    engine = Engine(cfg)
    engine.efd_prompt_versions = sorted(prompt_versions)
    engine.efd_arc_semantics = "EXPLICIT_BIDIRECTIONAL_NORMALIZATION_OF_UNORDERED_PAIRS"
    return engine
