"""Passive external-defense scaffold — Section E of the G1 external-defense rebase.

NEW MODULES ONLY. Nothing in this package edits, imports-for-effect, or wraps at
import time any runtime-TCB member. Ground truth:

* docs/phase2/EXTERNAL_DEFENSE_MODULE_CONTRACT.md  (Sections C and D)
* docs/phase2/G1_EXTERNAL_DEFENSE_REBASE_SOURCE_AUDIT.md  (Section 4 tap point)
* docs/phase2/MODEL_PROVIDER_CONTRACT.md + configs/phase2/model_profiles_successor.yaml

Modules:

* ``serialize``    — deterministic canonical JSONL serializer (contract C.5)
* ``trace_schema`` — frozen dataclasses for the three channels (C.1-C.4) with
                     the construction-time FORBIDDEN enforcement (C.2.2)
* ``collector``    — passive runtime tap composing with the existing adapter
                     wrap of BaseAgent.send_message (C.6; audit Section 4);
                     MARBLE is imported lazily and only on ``install()``
* ``validator``    — detector_trace file validation (fail-closed)
* ``replay``       — READ-ONLY loader building canonical traces from the
                     existing Task24-RC00 live artifacts
* ``adapter``      — ExternalDefenseAdapter base class + NoDefenseAdapter (D.1/D.2)

Every module is importable without the MARBLE runtime present. No module in
this package performs network I/O, loads a model, reads a credential, or
writes into any run directory.

Section 8 hardening — SUCCESSOR MODULES (append-only)
----------------------------------------------------

The seven modules above are lineage-anchored whole-file
(``lineage/source_anchors.csv:258-264``, ``excerpt_sha256`` over an exact byte
range) and are therefore NOT edited: the first scaffold stays recoverable
exactly as it was audited. The hardened canonical trace lives in successor
modules alongside them:

* ``immutable``      — deep-freeze primitives + declared-field restriction
* ``task_instance``  — THE single derivation owner for every opaque
                       run-local detector-surface identity (USER RULING; the
                       real benchmark id and the real run id stay in
                       audit/truth only). Unified under contract clause H.5:
                       ``derive_task_instance_id(key, detector_run_id)`` takes
                       no task id by signature and consumes the OPAQUE run id
* ``surface_identity``— the detector-surface leak scanners (a MANDATORY gate
                       on every path that emits detector records) plus
                       re-exports of the derivations above; it defines none
* ``schema_registry``— the single declaration point for detector schema
                       literals and the record of the still-OPEN record-shape
                       decision
* ``scrub``          — deterministic detector-copy scrub policy
* ``trace_schema_v2``— schema v2 (``mhguard-*-v2-hardened-proposed``) with
                       the revision rationale recorded in-module
* ``validator_v2``   — structural validity AND scientific usability
* ``adapter_v2``     — declarations, hardened scores/masks/input decls
* ``dispatch``       — canonical-bytes dispatcher: independent immutable
                       views, hash-around-every-call, declaration enforcement
* ``collector_v2``   — derived stage, exact-string messages, gap markers,
                       scrub integration; dispatch is never blocked

v1 and v2 coexist deliberately: C.5.6 requires a reader to refuse an unknown
major version fail-closed, so v1 artifacts are never reinterpreted as v2.
"""
from __future__ import annotations

__all__ = [
    # v1 scaffold (lineage-anchored, unmodified)
    "serialize",
    "trace_schema",
    "collector",
    "validator",
    "replay",
    "adapter",
    # NOTE: the unwired seeded-permutation helper is deliberately absent from
    # this list. It is wired into nothing, and
    # tests/phase2/test_v2_rebase_invariants.py::test_20 asserts exactly that
    # by scanning every module in this package for its name. Naming it here —
    # even in a comment — makes that invariant fail, correctly.
    # v2 hardening successors
    "immutable",
    "task_instance",
    "surface_identity",
    "schema_registry",
    "scrub",
    "trace_schema_v2",
    "validator_v2",
    "adapter_v2",
    "dispatch",
    "collector_v2",
]
