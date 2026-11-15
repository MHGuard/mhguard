"""Canonical vocabulary for the mock-first B1 canonical data pipeline.

Mock-first, no model, no network: every text/embedding field produced by
this package is synthetic and deterministic. Nothing under
``src/mhguard/data_pipeline/`` calls an external LLM API, downloads a model,
or opens a network socket.

Terms (as ratified by the R22-3 order):

* SOURCE UTTERANCE     -- one piece of text minted at the generation
  boundary, BEFORE any receiver fan-out. Exactly one per generation event,
  independent of how many receivers eventually see it.
* DELIVERY EVENT        -- one receiver-specific delivery of a source
  utterance. One source utterance fanned out to k receivers produces k
  delivery events sharing one ``source_utterance_id``.
* CANONICAL DELIVERY RECORD -- the raw schema-v3 row: one row per delivery
  event (see ``schema_v3.CanonicalDeliveryRecord``).
* MODEL-EVENT PROJECTION -- a later-stage view that reduces delivery events
  to whatever a given detector method actually consumes; not produced here.
* UTTERANCE EMBEDDING   -- a frozen vector attached to a source utterance
  (never to a delivery event directly), produced by a frozen encoder.
"""
from __future__ import annotations

SOURCE_UTTERANCE = "SOURCE UTTERANCE"
DELIVERY_EVENT = "DELIVERY EVENT"
CANONICAL_DELIVERY_RECORD = "CANONICAL DELIVERY RECORD"
MODEL_EVENT_PROJECTION = "MODEL-EVENT PROJECTION"
UTTERANCE_EMBEDDING = "UTTERANCE EMBEDDING"

#: Fixed role vocabulary. No role outside this tuple, and "?" is never valid.
CANONICAL_ROLES = ("INSERT", "LOCK", "VACUUM", "REDUNDANT_INDEX", "FETCH")

#: New literal for this stage. Additive: does NOT reuse any v2 schema literal.
SCHEMA_VERSION_V3 = "mhguard-canonical-delivery-v3-mock"

__all__ = [
    "SOURCE_UTTERANCE", "DELIVERY_EVENT", "CANONICAL_DELIVERY_RECORD",
    "MODEL_EVENT_PROJECTION", "UTTERANCE_EMBEDDING", "CANONICAL_ROLES",
    "SCHEMA_VERSION_V3",
]
