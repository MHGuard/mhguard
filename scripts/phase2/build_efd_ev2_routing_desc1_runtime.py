#!/usr/bin/env python3
"""Build the EV2R-DESC1 runtime clone from the EV2R clone.

Only ``marble/communication/evidence_first.py`` changes: ``_execute_read`` carries the dispatcher's provenance/semantics
metadata (signal_source, elapsed_reference, semantics, peak_rule,
history_range) into the own-observation memory event and the tool message,
and ``render_memory_view`` shares exact metadata definitions within each view.
Session prompts use a concise partner label when the full G1 capability card
is present; the contact-time peer list keeps the full public profile (EV2R
form, live amendment 2026-09-09). Self profiles, private instructions and raw
events retain their existing meaning.
Section reservations and recent unique history are the 2026-09-09 memory revision.
Round policy, contact passes, total budgets, tool-call handling and every A/B/C
evidence patch are inherited verbatim. The EV2R clone and its build record
are not touched, so recorded EV2R runs stay reproducible.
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
BASE = REPO / ".research/local/marble_runtime_efd_evidence_routing_v1"
TARGET = REPO / ".research/local/marble_runtime_efd_evidence_routing_desc1_v1"
#: peer-order amendment (user decision 2026-09-10): the contact-time neighbour list is shown in a
#: deterministic pseudo-random order per decision. The R2 clone (TARGET) keeps the configured order.
PEER_ORDER_CONFIGURED = "CONTACT_PEER_ORDER_CONFIGURED_V1"
PEER_ORDER_RANDOM = "CONTACT_PEER_ORDER_RANDOM_PER_DECISION_V1"
TARGET_RANDOM = REPO / ".research/local/marble_runtime_efd_evidence_routing_desc1_randorder_v1"
REL = "marble/communication/evidence_first.py"
COMPOSE_REL = "marble/environments/db_env_docker/docker-compose.yml"
# parallel streams (2026-09-09): compose pins this slot's postgres_db/prometheus to MHGUARD_DBENV_CPUSET;
# unset -> the key is absent from the rendered config -> upstream behaviour. Non-code file: *.py digest unaffected.
COMPOSE_PG_ANCHOR = ("    command: postgres -c shared_preload_libraries=pg_stat_statements -c pg_stat_statements.track=all "
                     "-c max_connections=200 -c log_min_error_statement=info -c logging_collector=on\n")
COMPOSE_PROM_ANCHOR = "    command:\n      - '--config.file=/etc/prometheus/prometheus.yml'\n"
COMPOSE_CPUSET_LINE = '    cpuset: "${MHGUARD_DBENV_CPUSET:-}"\n'
SCHEMA = "efd-ev2-routing-desc1-runtime-build-v1"
METADATA_VERSION = "EV2R_DESC1_OBSERVATION_METADATA_COMPACT_V2"


def replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise ValueError(f"runtime anchor count != 1: {old[:80]!r}")
    return text.replace(old, new)


def patch(text: str, *, peer_order: str = PEER_ORDER_CONFIGURED) -> str:
    # 1. marker + the metadata key list (checked by the DESC1 experiment binding)
    text = replace_once(
        text,
        'CONSULTATION_HOOKS_VERSION = "DB_CONSULTATION_RUNTIME_HOOKS_V1"\n',
        'CONSULTATION_HOOKS_VERSION = "DB_CONSULTATION_RUNTIME_HOOKS_V1"\n'
        '#: EV2R-DESC1: dispatcher-supplied observation metadata carried into the\n'
        '#: memory event, the tool message and the memory rendering (never invented\n'
        '#: here; absent keys stay absent).\n'
        f'OBSERVATION_METADATA_VERSION = "{METADATA_VERSION}"\n'
        'MEMORY_VIEW_SELECTION_VERSION = "EV2R_DESC1_SECTION_MEMORY_V2"\n'
        'OBSERVATION_METADATA_KEYS = ("signal_source", "elapsed_reference", "semantics",\n'
        '                             "peak_rule", "history_range")\n')
    # 2. _execute_read: event + tool message carry the metadata
    text = replace_once(
        text,
        '        "explanation": result.get("explanation"),\n'
        '    }\n'
        '    agent.memory.update(agent.agent_id, event)\n',
        '        "explanation": result.get("explanation"),\n'
        '    }\n'
        '    # EV2R-DESC1: provenance/semantics metadata stamped by the dispatcher.\n'
        '    metadata = {k: result[k] for k in OBSERVATION_METADATA_KEYS\n'
        '                if result.get(k) not in (None, "", {}, [])}\n'
        '    event.update(metadata)\n'
        '    agent.memory.update(agent.agent_id, event)\n')
    text = replace_once(
        text,
        '    if result.get("explanation"):\n'
        '        payload["explanation"] = result["explanation"]\n'
        '    text, cut = _clip(str(result["text"]), policy.tool_result_char_budget)\n',
        '    if result.get("explanation"):\n'
        '        payload["explanation"] = result["explanation"]\n'
        '    payload.update(metadata)\n'
        '    text, cut = _clip(str(result["text"]), policy.tool_result_char_budget)\n')
    text = replace_once(
        text,
        '              collected_at=result["collected_at"], truncated_for_prompt=cut,\n'
        '              tool_call_id=call["id"])\n',
        '              collected_at=result["collected_at"], truncated_for_prompt=cut,\n'
        '              tool_call_id=call["id"], signal_source=result.get("signal_source"),\n'
        '              observation_metadata_keys=sorted(metadata))\n')
    # 3. Replace only the DESC1 memory entrypoint; the project renderer owns
    # the approved per-section reservations and recent-message selection.
    begin = text.index('def render_memory_view(')
    end = text.index('def _peer_descriptions(', begin)
    text = text[:begin] + (
        'def render_memory_view(agent: Any, policy: CommunicationPolicy, *,\n'
        '                       exclude_session_id: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:\n'
        '    """DESC1: guaranteed section space and recent unique peer history."""\n'
        '    from efd_v2.compact_memory_desc1 import render\n'
        '    return render(agent, policy, clip=_clip, exclude_session_id=exclude_session_id)\n\n\n'
    ) + text[end:]
    # Live amendment 2026-09-09 (PEER_LABEL_REVERT): the contact-time peer
    # list and the new_communication_session tool description keep the FULL
    # public profile exactly as in EV2R. The compact "id: Role ..." peer list
    # made gpt-4o-mini address peers by id inside the message and omit the
    # required target_agent_id argument (29 of 142 contact calls, 0 of 945 in
    # EV2R), which no bounded retry could keep below the round-completion
    # threshold. Only the session prompt keeps the concise partner label.
    text = replace_once(text,
        '    text = (_task_line(task) + "\\n" + memory_text\n',
        '    partner_profile = partner.get_profile()\n'
        '    if consultation_context is not None:\n'
        '        from efd_v2.compact_guidance_desc1 import public_peer_label\n'
        '        partner_profile = public_peer_label(partner_profile)\n'
        '    text = (_task_line(task) + "\\n" + memory_text\n')
    text = replace_once(text, 'f"{partner.agent_id} ({partner.get_profile()}):\\n"',
                        'f"{partner.agent_id} ({partner_profile}):\\n"')
    if peer_order == PEER_ORDER_RANDOM:
        text = patch_peer_order(text)
    elif peer_order != PEER_ORDER_CONFIGURED:
        raise ValueError(f"unknown peer order policy {peer_order!r}")
    return text


def patch_peer_order(text: str) -> str:
    """Peer-order amendment (user decision 2026-09-10). Membership, public
    profiles, ACL, the tool enum and the capability cards are unchanged; only
    the ORDER in which the allowed out-neighbours are listed at a contact
    decision becomes a deterministic per-decision permutation, recorded in
    the trace with its seed material. The G1 guidance cards follow the shown
    order through the experiment's own renderer (installed at activation)."""
    text = replace_once(text, "import uuid\n", "import hashlib\nimport random\nimport uuid\n")
    text = replace_once(
        text,
        'OBSERVATION_METADATA_KEYS = ("signal_source", "elapsed_reference", "semantics",\n'
        '                             "peak_rule", "history_range")\n',
        'OBSERVATION_METADATA_KEYS = ("signal_source", "elapsed_reference", "semantics",\n'
        '                             "peak_rule", "history_range")\n'
        '#: peer-order amendment (user decision 2026-09-10): the allowed out-neighbour list of a\n'
        '#: contact decision is shown in a deterministic pseudo-random order per decision, so list\n'
        '#: position no longer decides the choice. Membership, profiles, ACL, tool enum and cards\n'
        '#: are unchanged; the shown order and its seed material are recorded in the trace.\n'
        f'CONTACT_PEER_ORDER_POLICY = "{PEER_ORDER_RANDOM}"\n'
        '#: installed by the experiment activation: (self_role, cards_in_shown_order) -> guidance text\n'
        'CONTACT_GUIDANCE_RENDERER = None\n')
    text = replace_once(
        text,
        'def _contact_guidance_suffix(engine: Any, agent: Any,\n',
        'def _contact_peer_order(engine: Any, agent: Any, peers: Sequence[Tuple[str, str]], *,\n'
        '                        round_index: int, trace: "EfdTrace") -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:\n'
        '    """Deterministic per-decision permutation of the allowed out-neighbour list\n'
        '    (peer-order amendment). Seed material: policy id, unit id (consultation\n'
        '    context when present), speaker, round and the speaker\'s contact-decision\n'
        '    ordinal so far; identical inputs give identical orders."""\n'
        '    ctx = getattr(engine, "consultation_context", None)\n'
        '    unit_id = str(getattr(ctx, "unit_id", "") or "")\n'
        '    ordinal = sum(1 for e in trace.events\n'
        '                  if e.get("kind") == "contact_peer_order" and e.get("speaker") == agent.agent_id)\n'
        '    material = json.dumps([CONTACT_PEER_ORDER_POLICY, unit_id, str(agent.agent_id), int(round_index), ordinal],\n'
        '                          separators=(",", ":"))\n'
        '    seed = int(hashlib.sha256(material.encode("utf-8")).hexdigest()[:16], 16)\n'
        '    ordered = list(peers)\n'
        '    random.Random(seed).shuffle(ordered)\n'
        '    return ordered, {"policy": CONTACT_PEER_ORDER_POLICY, "seed_material": material,\n'
        '                     "configured_order": [str(t) for t, _p in peers],\n'
        '                     "shown_order": [str(t) for t, _p in ordered]}\n'
        '\n'
        '\n'
        'def _contact_guidance_suffix(engine: Any, agent: Any,\n')
    text = replace_once(
        text,
        '    if offered != expected:\n'
        '        raise ConsultationContextError(\n'
        '            f"{agent.agent_id}: allowed targets {list(offered)} differ from the "\n'
        '            f"capability-card set {list(expected)}; refusing to render guidance")\n'
        '    text = ctx.contact_guidance_by_actor.get(agent.agent_id)\n'
        '    if not isinstance(text, str) or not text.strip():\n'
        '        raise ConsultationContextError(f"{agent.agent_id}: no contact guidance text")\n'
        '    return text\n',
        '    if sorted(offered) != sorted(expected):\n'
        '        raise ConsultationContextError(\n'
        '            f"{agent.agent_id}: allowed targets {list(offered)} differ from the "\n'
        '            f"capability-card set {list(expected)}; refusing to render guidance")\n'
        '    text = ctx.contact_guidance_by_actor.get(agent.agent_id)\n'
        '    if not isinstance(text, str) or not text.strip():\n'
        '        raise ConsultationContextError(f"{agent.agent_id}: no contact guidance text")\n'
        '    if offered != expected:\n'
        '        # peer-order amendment: the cards follow the shown order; rendered by the\n'
        '        # experiment\'s own renderer (installed at activation), never rewritten here\n'
        '        if CONTACT_GUIDANCE_RENDERER is None:\n'
        '            raise ConsultationContextError(\n'
        '                f"{agent.agent_id}: shown peer order differs from the card order and no "\n'
        '                "guidance renderer is installed")\n'
        '        cards = {str(c.actor_id): c for c in (ctx.capability_cards_by_actor.get(agent.agent_id) or ())}\n'
        '        role = ctx.public_role_by_actor.get(agent.agent_id)\n'
        '        try:\n'
        '            check = CONTACT_GUIDANCE_RENDERER(role, [cards[t] for t in expected])\n'
        '        except KeyError as exc:\n'
        '            raise ConsultationContextError(f"{agent.agent_id}: no capability card for {exc}") from exc\n'
        '        if check != text:\n'
        '            raise ConsultationContextError(\n'
        '                f"{agent.agent_id}: the installed guidance renderer does not reproduce the context text")\n'
        '        text = CONTACT_GUIDANCE_RENDERER(role, [cards[t] for t in offered])\n'
        '    return text\n')
    text = replace_once(
        text,
        '    peers = _peer_descriptions(engine, agent)\n'
        '    consult_record = _consultation_record(engine, agent.agent_id, [t for t, _p in peers])\n',
        '    peers = _peer_descriptions(engine, agent)\n'
        '    peers, peer_order = _contact_peer_order(engine, agent, peers, round_index=round_index, trace=trace)\n'
        '    trace.add("contact_peer_order", phase=phase, speaker=agent.agent_id, round=round_index, **peer_order)\n'
        '    consult_record = _consultation_record(engine, agent.agent_id, [t for t, _p in peers])\n')
    return text


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def patch_compose(text: str) -> str:
    text = replace_once(text, COMPOSE_PG_ANCHOR, COMPOSE_PG_ANCHOR + COMPOSE_CPUSET_LINE)
    text = replace_once(text, COMPOSE_PROM_ANCHOR, COMPOSE_PROM_ANCHOR + COMPOSE_CPUSET_LINE)
    return text


def build(*, peer_order: str = PEER_ORDER_CONFIGURED, target: Path = None) -> dict:
    global TARGET
    TARGET = Path(target) if target is not None else (TARGET_RANDOM if peer_order == PEER_ORDER_RANDOM else TARGET)
    original = (BASE / REL).read_text()
    updated = patch(original, peer_order=peer_order)
    compile(updated, str(TARGET / REL), "exec")
    if TARGET.exists():
        rec = json.loads((TARGET / "RUNTIME_BUILD_RECORD.json").read_text())
        if rec.get("schema") != SCHEMA:
            raise ValueError("target exists and is not this builder's output")
        if sha(TARGET / REL) != rec["patched_file_sha256"]:
            raise ValueError("target runtime was edited after its build record")
    else:
        shutil.copytree(BASE, TARGET, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git", "logs", "logs.json"))
    (TARGET / REL).write_text(updated)
    compose_original = (BASE / COMPOSE_REL).read_text()
    (TARGET / COMPOSE_REL).write_text(patch_compose(compose_original))
    record = {"schema": SCHEMA, "base": _rel(BASE), "target": _rel(TARGET),
              "base_build_record_sha256": sha(BASE / "RUNTIME_BUILD_RECORD.json"),
              "base_file_sha256": sha(BASE / REL), "patched_file_sha256": sha(TARGET / REL),
              "changed_files_vs_ev2r": [REL], "observation_metadata_version": METADATA_VERSION,
              "cooperation_policy_id": "EV2R_TWO_PASS_MIN3_V1",
              "round_continuation_policy": "CONTINUE_AFTER_CONTACT_PROTOCOL_ERROR_V1",
              "evidence_policy_id": "EVIDENCE_V2_ABC",
              "description_policy_id": "EV2R_DESC1_COMPACT_DESCRIPTIONS_V2",
              "memory_view_selection_version": "EV2R_DESC1_SECTION_MEMORY_V2",
              "contact_peer_order_policy_id": peer_order,
              "compose_cpuset_interpolation": True, "compose_sha256": sha(TARGET / COMPOSE_REL),
              "diff": "".join(difflib.unified_diff(original.splitlines(True), updated.splitlines(True),
                                                  fromfile="EV2R/" + REL, tofile="EV2R-DESC1/" + REL))}
    (TARGET / "RUNTIME_BUILD_RECORD.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: v for k, v in record.items() if k != "diff"}, indent=2))
    return record


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="build the EV2R-DESC1 runtime clone")
    ap.add_argument("--peer-order", choices=(PEER_ORDER_CONFIGURED, PEER_ORDER_RANDOM), default=PEER_ORDER_CONFIGURED,
                    help="configured = R2 clone (default target ..._desc1_v1); random = peer-order amendment (default target ..._desc1_randorder_v1)")
    ap.add_argument("--target", default=None, help="clone directory (defaults by --peer-order)")
    a = ap.parse_args()
    build(peer_order=a.peer_order, target=a.target)
