"""Lossless context compaction, request isolation, budgets and public ACL cards."""
import copy
import json
import re
from types import SimpleNamespace

import pytest

from efd_v2 import compact_memory_desc1 as M
from efd_v2 import compact_guidance_desc1 as C
from efd_v2 import tool_descriptions_desc1 as T
from efd_v2 import db_consultation_guidance as G


def clip(text, limit):
    return (text, False) if len(text) <= limit else (text[:limit], True)


def observation(i, tool="incident_lock_channel"):
    return {"type": "own_observation", "observation_id": f"obs-{i}", "tool": tool,
            "channel": "LOCK_CHANNEL", "status": "observed", "row_count": 1,
            "collected_at": f"2026-09-09T01:{i:02d}:00+00:00",
            "measurement_window": [f"start-{i}", f"end-{i}"],
            "text": f"waiting_lock_count | update_time_ms\n{i} | {i}.125",
            "signal_source": "incident_snapshot_series", "elapsed_reference": T.INCIDENT_ELAPSED_REFERENCE,
            "semantics": T.result_semantics(tool), "peak_rule": T.incident_peak_rule("LOCK_CHANNEL")}


def actor(events):
    return SimpleNamespace(working_note="", memory=SimpleNamespace(retrieve_all=lambda: events))


def policy(budget=12000):
    return SimpleNamespace(memory_view_char_budget=budget, tool_result_char_budget=6000)


def test_repeated_observations_have_one_complete_definition_and_distinct_values():
    events = [observation(i) for i in range(12)]
    original = copy.deepcopy(events)
    text, audit = M.render(actor(events), policy(), clip=clip)
    assert not audit["truncated"]
    assert text.count(T.INCIDENT_ELAPSED_REFERENCE) == 1
    assert text.count('M[1]=') == 1 and audit["metadata_definitions"] == 1
    for event in events:
        assert event["text"] in text
        assert event["collected_at"] in text
        assert M.compact_json(event["measurement_window"]) in text
        assert M.resolve_metadata(text, event["observation_id"]) == M.metadata_of(event)
    assert events == original


def test_history_intervals_and_unknown_semantic_fields_are_not_merged():
    events = [observation(i, "lock_metric_history") for i in range(3)]
    for i, event in enumerate(events):
        event["signal_source"] = "metric_history"
        event["elapsed_reference"] = T.HISTORY_ELAPSED_REFERENCE
        event.pop("peak_rule")
        event["history_range"] = {"query_start_utc": f"start-{i}", "query_end_utc": f"end-{i}",
                                  "step_s": 3, "lookback_s": 900, "baseline_basis": f"basis-{i}"}
        event["semantics"]["future_field"] = {"precise_unit": "microseconds", "scale": 0.123456789}
    text, _ = M.render(actor(events), policy(), clip=clip)
    for event in events:
        assert M.resolve_metadata(text, event["observation_id"]) == M.metadata_of(event)


@pytest.mark.parametrize("budget", [250, 1000, 3000, 12000])
def test_budget_counts_legend_and_no_orphan_references(budget):
    events = [observation(i) for i in range(30)]
    events[-1]["text"] = "too large " * 1000
    text, audit = M.render(actor(events), policy(budget), clip=clip)
    assert len(text) <= budget
    ids = re.findall(r"^- \[(obs-\d+)\] tool ", text, flags=re.M)
    assert len(ids) == audit["included"]["own_observation"]
    assert len(ids) + audit["omitted"]["own_observation"] == len(events)
    assert audit["truncated"]
    for oid in ids:
        assert M.resolve_metadata(text, oid) == M.metadata_of(next(e for e in events if e["observation_id"] == oid))
    refs = {int(x) for x in re.findall(r", meta=(\d+)[,:]", text)}
    defs = {int(x) for x in re.findall(r"^M\[(\d+)\]=", text, flags=re.M)}
    assert refs == defs


def test_no_other_actor_or_excluded_session_memory_and_requests_are_self_contained():
    a, b = observation(1), observation(2)
    a["session_id"] = "exclude-me"
    text, audit = M.render(actor([a, b]), policy(), clip=clip, exclude_session_id="exclude-me")
    assert "[obs-1]" not in text and audit["included"]["own_observation"] == 1
    assert M.resolve_metadata(text, "obs-2") == M.metadata_of(b)
    other = observation(3, "pg_locks")
    second, _ = M.render(actor([other]), policy(), clip=clip)
    assert "[obs-2]" not in second
    assert M.resolve_metadata(second, "obs-3") == M.metadata_of(other)


def test_peer_messages_are_verbatim_when_observation_cannot_fit_total_budget():
    message = {"type": "peer_message", "session_id": "peer-sid", "sender_actor_id": "agent2",
               "text": "Reported UPDATE, not SELECT; 42.125 ms at incident t+3 s."}
    events = [observation(1), message]
    text, audit = M.render(actor(events), policy(400), clip=clip)
    assert message["text"] in text
    assert audit["included"]["peer_message"] == 1 and audit["omitted"]["own_observation"] == 1


def test_duplicate_role_cards_keep_actor_mapping_tools_columns_limits_once():
    cat = T.CATALOG_DESC1["LOCK"]
    cards = [G.CapabilityCard(actor_id=a, public_role="LOCK", authorized_read_tools=("read_pg_locks",),
                             projection_columns=(("pg_locks", ("pid", "waiting_lock_count")),), **cat)
             for a in ("agent2", "agent5")]
    cfg = {"role_aliases": {}}
    C.apply_wording(cfg)
    text = C.render_contact_guidance("INSERT", cards, cfg)
    assert "agent2, agent5 (public role LOCK)" in text
    assert text.count("read_pg_locks") == 1
    assert text.count("waiting_lock_count") == 1
    assert cat["unavailable_here"] in text
    assert text.count(T.INCIDENT_CAPABILITY_COMMON) == 1
    assert "No role quota" in text and "skip when nothing useful remains" in text


def test_only_known_public_profile_is_shortened():
    assert C.public_peer_label("Security rules.\nRole: Lock and Concurrency Specialist.\nOther rules.") == "Role: Lock and Concurrency Specialist."
    unknown = "Custom profile with detailed capability not in the standard cards."
    assert C.public_peer_label(unknown) == unknown


def message(i, sender="agent2", receiver="agent1", kind="peer_message", text=None):
    return {"type": kind, "session_id": f"session-{i}", "delivery_event_id": f"delivery-{i}",
            "sender_actor_id": sender, "receiver_actor_id": receiver,
            "text": text if text is not None else f"Message {i}: " + "measured UPDATE time in ms; " * 25}


def test_late_round_peer_history_does_not_starve_own_observations():
    events = [observation(i) for i in range(8)]
    for i in range(100):
        events.append(message(i))
        events.append(message(1000+i, sender="agent1", receiver="agent2", kind="peer_message_sent"))
    a = actor(events)
    a.working_note = "working note " * 200
    raw = copy.deepcopy(events)
    text, audit = M.render(a, policy(), clip=clip)
    assert len(text) <= 12000
    assert audit["reserved_chars"] == M.RESERVATIONS
    assert audit["included"]["own_observation"] >= 2
    assert M.resolve_metadata(text, "obs-7") == M.metadata_of(events[7])
    for k in ("peer_message", "peer_message_sent"):
        assert 2 <= audit["included"][k] <= 6
        assert audit["filtered"][k]["recency_limit"] == 94
    assert not audit["working_note_clipped"]
    assert events == raw


def test_recent_unique_selection_keeps_latest_occurrence_and_other_sources():
    events = [message(i, text=f"earlier {i}") for i in range(8)]
    events += [message(10, text="UPDATE 10 ms"), message(11, text="UPDATE   10 ms"),
               message(12, sender="agent3", text="UPDATE 10 ms"),
               message(13, text="UPDATE 100 ms"), message(14, text="SELECT 10 ms")]
    text, audit = M.render(actor(events), policy(), clip=clip)
    assert audit["included"]["peer_message"] == 6
    assert audit["filtered"]["peer_message"] == {"duplicate": 1, "recency_limit": 6}
    selected = audit["selected_event_ids"]["peer_message"]
    assert selected == ["delivery-6", "delivery-7", "delivery-11", "delivery-12", "delivery-13", "delivery-14"]
    assert "UPDATE   10 ms" in text  # normalize the matching key, not the displayed text
    assert "from agent3" in text
    assert audit["omitted"]["peer_message"] == 7
    assert not audit["truncated"] and audit["selection_applied"]


def test_same_payload_to_different_recipients_is_not_deduplicated():
    events = [message(i, sender="agent1", receiver=f"agent{i+2}", kind="peer_message_sent", text="UPDATE 8 ms")
              for i in range(3)]
    text, audit = M.render(actor(events), policy(), clip=clip)
    assert audit["included"]["peer_message_sent"] == 3
    assert audit["filtered"]["peer_message_sent"]["duplicate"] == 0
    assert text.count("UPDATE 8 ms") == 3


def test_unused_peer_space_is_available_for_observations():
    events = [observation(i) for i in range(40)]
    text, audit = M.render(actor(events), policy(), clip=clip)
    assert audit["section_chars"]["own_observation"] > M.RESERVATIONS["own_observation"]
    assert len(text) <= 12000
    assert audit["section_chars"]["peer_message"] == audit["section_chars"]["peer_message_sent"] == 0


def test_oversized_note_cannot_take_the_observation_reservation():
    events = [observation(i) for i in range(20)] + [message(i) for i in range(6)]
    a = actor(events)
    a.working_note = "unchanged original note " * 5000
    original = a.working_note
    text, audit = M.render(a, policy(), clip=clip)
    assert len(text) <= 12000 and audit["working_note_clipped"]
    assert audit["included"]["own_observation"] >= 2
    assert "[truncated]" in text and a.working_note == original


def test_current_session_is_excluded_before_dedup_and_recent_selection():
    events = [message(i, text=f"past {i}") for i in range(6)]
    events += [dict(message(i+10, text=f"active {i}"), session_id="active") for i in range(20)]
    text, audit = M.render(actor(events), policy(), clip=clip, exclude_session_id="active")
    assert audit["available"]["peer_message"] == 6
    assert audit["included"]["peer_message"] == 6
    assert "active" not in text


@pytest.mark.parametrize("budget", [0, 20, 250, 3000, 12000])
def test_reservation_accounting_and_omission_reasons_are_complete(budget):
    events = [observation(i) for i in range(20)] + [message(i) for i in range(20)]
    text, audit = M.render(actor(events), policy(budget), clip=clip)
    assert len(text) <= budget
    assert sum(audit["reserved_chars"].values()) == budget
    assert sum(audit["section_chars"].values()) <= budget
    for k in audit["available"]:
        assert audit["omitted"][k] == sum(audit["filtered"][k].values()) + audit["budget_omitted"][k]
        assert audit["available"][k] == audit["included"][k] + audit["omitted"][k]
