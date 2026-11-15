"""EVIDENCE_FIRST_DELIBERATION_V2 -- project-side adapter package.

The MARBLE-side procedure lives in the project-local runtime copy
(``.research/local/marble_runtime_efd_v2/marble/communication/evidence_first.py``).
This package is the project side of the same design (spec sections 4, 7, 10;
local audit sections 3.1-3.4): the V2 tool gate, the actor-aware read
dispatcher over the existing ACL and observer backend, the adapter binding
that forwards FULL typed message lists through the existing provider wrapper,
the engine builder that carries the ``communication`` block, and the pilot
runner that reuses the P3 preparation, governed transport, budget ledger and
source-stream recorder.

Nothing in this package touches the pinned ``MARBLE/`` checkout, the P3
runtime copy, or any frozen P3 artifact. Importing it performs no I/O.
"""
