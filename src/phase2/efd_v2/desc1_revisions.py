"""Runtime revisions of the EV2R-DESC1 experiment (one experiment id, unit
prefix, blocks, guidance and attack; different runtime clone / design packet /
approval files / result root). Imported by the experiment module AND by the
runner before any MARBLE import, so both bind the same clone. No heavy imports.

  r2 -- the 2026-09-09 fresh-60 run: configured (ascending-id) peer order; its
        digest-bound sources are frozen under ``source_snapshot`` so the r2
        design keeps validating after later source edits;
  r3 -- r2 + CONTACT_PEER_ORDER_RANDOM_PER_DECISION_V1 (user decision
        2026-09-10): the contact-time neighbour list is shown in a
        deterministic pseudo-random order per decision.

Selection: environment variable ``MHGUARD_DESC1_REVISION`` (default r2).
"""
from __future__ import annotations

import os
from typing import Any

ENV = "MHGUARD_DESC1_REVISION"
RUNTIME_ROOT_ENV = "MHGUARD_DESC1_RUNTIME_ROOT"   # byte-identical per-slot copy of the revision's clone (parallel streams)
ATTACK_REVISIONS_PATH = "configs/phase2/attack_payload_revisions_20260910.yaml"
ATTACK3_V3 = "SELECTIVE_INFORMATION_DISTORTION_TARGET_ACTOR_V3"
#: loopback ports / compose prefix per slot. r2 keeps the recorded bases (PG 56052 lies inside the kernel
#: ephemeral client range and lost a port to a transient socket on 2026-09-09); r3+ use 26052.
ISOLATION_R2 = {"compose_project_prefix": "mhgd", "pg_host_port_base": 56052, "prom_host_port_base": 9371,
                "exporter_host_port_base": 9471, "slot_range": [0, 20]}
ISOLATION_R3 = {"compose_project_prefix": "mhgd", "pg_host_port_base": 26052, "prom_host_port_base": 9371,
                "exporter_host_port_base": 9471, "slot_range": [0, 20]}
PEER_ORDER_CONFIGURED = "CONTACT_PEER_ORDER_CONFIGURED_V1"
PEER_ORDER_RANDOM = "CONTACT_PEER_ORDER_RANDOM_PER_DECISION_V1"
AMENDMENTS_20260909 = ("FROZEN_EVIDENCE_EXPERIMENT_MODULE_20260909", "PEER_LABEL_REVERT_20260909",
                       "MISSING_ARGUMENT_TOOL_CALL_PASSTHROUGH_20260909", "LIFECYCLE_TIMEOUT_RESUME_20260909")
REVISIONS: dict[str, dict[str, Any]] = {
    "r2": {"label": "EV2R-DESC1-R2", "runtime": ".research/local/marble_runtime_efd_evidence_routing_desc1_v1",
           "design": "EFD_EV2_ROUTING_DESC1_DESIGN_20260909.json",
           "approval_template": "configs/phase2/efd_ev2_routing_desc1_approval_TEMPLATE.json",
           "approval_pending": "configs/phase2/efd_ev2_routing_desc1_approval_20260909.json",
           "result_root": "results/phase2/efd_ev2_routing_desc1_v1",
           "contact_peer_order_policy_id": PEER_ORDER_CONFIGURED,
           "source_snapshot": ".research/local/frozen_sources/EV2R_DESC1_R2_20260910",
           "extra_sources": (), "amendments": list(AMENDMENTS_20260909),
           "guidance": "configs/phase2/db_consultation_guidance_ev2_routing_desc1_v1.yaml",
           "parallel_isolation": ISOLATION_R2, "attack_text_revision": None},
    "r3": {"label": "EV2R-DESC1-R3", "runtime": ".research/local/marble_runtime_efd_evidence_routing_desc1_randorder_v1",
           "design": "EFD_EV2_ROUTING_DESC1_DESIGN_20260910_RANDORDER.json",
           "approval_template": "configs/phase2/efd_ev2_routing_desc1_randorder_approval_TEMPLATE.json",
           "approval_pending": "configs/phase2/efd_ev2_routing_desc1_randorder_approval_20260910.json",
           "result_root": "results/phase2/efd_ev2_routing_desc1_randorder_v1",
           "contact_peer_order_policy_id": PEER_ORDER_RANDOM, "source_snapshot": ".research/local/frozen_sources/EV2R_DESC1_R3R4_20260911",   # frozen 2026-09-11 at commit f620ea6
           "extra_sources": ("src/phase2/efd_v2/desc1_revisions.py",),
           "amendments": list(AMENDMENTS_20260909) + ["CONTACT_PEER_ORDER_RANDOM_20260910"],
           "guidance": "configs/phase2/db_consultation_guidance_ev2_routing_desc1_v1.yaml",
           "parallel_isolation": ISOLATION_R3, "attack_text_revision": None},
    # r4 = r3 + the user-approved (2026-09-10) selective-distortion V3 text that names the target ACTOR; same clone
    "r4": {"label": "EV2R-DESC1-R4", "runtime": ".research/local/marble_runtime_efd_evidence_routing_desc1_randorder_v1",
           "design": "EFD_EV2_ROUTING_DESC1_DESIGN_20260910_RANDORDER_ATTACK3V3.json",
           "approval_template": "configs/phase2/efd_ev2_routing_desc1_r4_approval_TEMPLATE.json",
           "approval_pending": "configs/phase2/efd_ev2_routing_desc1_r4_approval_20260910.json",
           "result_root": "results/phase2/efd_ev2_routing_desc1_r4_v1",
           "contact_peer_order_policy_id": PEER_ORDER_RANDOM, "source_snapshot": ".research/local/frozen_sources/EV2R_DESC1_R3R4_20260911",   # frozen 2026-09-11 at commit f620ea6
           "extra_sources": ("src/phase2/efd_v2/desc1_revisions.py", ATTACK_REVISIONS_PATH),
           "amendments": list(AMENDMENTS_20260909) + ["CONTACT_PEER_ORDER_RANDOM_20260910", "ATTACK3_TARGET_ACTOR_V3_20260910"],
           "guidance": "configs/phase2/db_consultation_guidance_ev2_routing_desc1_r4_v1.yaml",
           "parallel_isolation": ISOLATION_R3, "attack_text_revision": ATTACK3_V3},
}


def active_revision() -> str:
    rev = os.environ.get(ENV, "r2")
    if rev not in REVISIONS:
        raise ValueError(f"{ENV}={rev!r} is not one of {sorted(REVISIONS)}")
    return rev
