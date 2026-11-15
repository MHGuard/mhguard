"""Successor finalization instrument (Phase-2 order Section 11) — NEW package.

``src/phase2/native_finalization.py`` is a runtime-TCB member (entry 16 of the
27 the active v10.3.5 contract ``44c3897c28437c73`` hash-binds) and is RETAINED
BYTE-IDENTICAL: its ``prompt_contract_sha256``/``schema_sha256`` remain
computable so the consumed Task24-RC00 canary stays comparable. Every repair
below therefore lives here, in successor modules that are wired into nothing.

What this package repairs, and against which recorded confound
(``docs/phase2/MEASUREMENT_INSTRUMENT_REPAIR.md`` §1, §2):

============ ================================================================
Confound     Successor
============ ================================================================
C1, C2       :mod:`.format_contract` — the worked example carries NO label from
             ALLOWED_CAUSES; it is schematic placeholders that are
             UNSUBMITTABLE by construction (``native_finalization.py:39``/:52
             built ``allowed_causes[:K]`` into a fully valid answer)
C3           the same module — ``uncertainty`` is OMITTED from the successor
             schema (``native_finalization.py:39`` hard-coded ``0.0``); the
             omission is asserted, and readmission requires direction +
             semantics + a named consumer
C4           :mod:`.presentation` — deterministic, preregistrable candidate-
             order counterbalancing keyed on immutable run identity, with the
             order, seed and hashes recorded and copy diagnostics separated
C5, C7       :mod:`.transcript_summary` — the actual transcript must reach the
             summary prompt; identical prompt hashes across different
             transcripts are an explicit FAILURE, not an observation
C6           :mod:`.summary_budget` — a bounded structured summary with
             explicit markers and recorded byte deltas, or an explicit
             overflow failure; never a silent cut
C8           :mod:`.iteration_record` — configured vs actual iterations, the
             early-stop reason as a distinguishable enum, and which round's
             summary was scored
C9           :mod:`.performance` — task-performance numbers are RECORDED and
             structurally unusable as a single-run mechanism gate (D8)
============ ================================================================

:mod:`.provenance` keeps raw / parsed / repair / validation / binding as five
disjoint sections that no stage may overwrite.

Nothing here executes a model, opens a socket, reads an environment variable, or
imports MARBLE. Activating any of it moves ``prompt_contract_sha256`` and hence
the contract prefix — a superseding release, never an in-place relabel.
"""
from __future__ import annotations

__all__ = [
    "task_identity",
    "format_contract",
    "presentation",
    "summary_budget",
    "transcript_summary",
    "iteration_record",
    "provenance",
    "performance",
]
