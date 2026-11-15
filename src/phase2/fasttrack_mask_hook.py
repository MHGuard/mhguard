"""Dormant Fast Track mask hook: UPSTREAM_FAITHFUL_ALL_OUTGOING_EDGE_SUPPRESSION.

P0-SOURCE-SUCCESSOR-AND-SUCCESSOR-CANDIDATE-SHIPPING-V1, user custom decision
set (2026-08-29) as CORRECTED by the same-session user amendment
"BlindGuard/G-Safeguard upstream-faithful masking". Materialized in
``configs/phase2/mhguard_fasttrack_p0_machine_contract_v1.json``
(``mask_semantics``).

WHAT THE MASK IS, EXACTLY (upstream parity)
===========================================
BlindGuard@1889c20 and G-Safeguard@890c99f share one remediation primitive
(both ``PI/agents.py:308-331``, condition ``:319-321``; detected agents keep
generating, ``:328-331``): a detected agent CONTINUES executing, but its
utterances are not placed into other agents' next-turn context. The common
causal semantics is therefore ALL-OUTGOING-EDGE SUPPRESSION of the masked
sender -- never agent removal and never bilateral isolation:

  * the masked sender continues to act/generate;
  * the masked sender may still RECEIVE normal incoming actor messages;
  * ONLY the masked sender's actor-to-actor deliveries are withheld from
    other actors (mailbox, memory, prompt, receiver-visible chat history);
  * no placeholder, no ``[MASKED]``, no fabricated reply;
  * the masking fact itself is never exposed in another actor's
    model-visible context.

CORRECTION RECORD. An earlier revision of this module (same session)
implemented ADAPTER_LEVEL_OUTGOING_CAPABILITY_WITHHOLDING -- stripping the
initiation tool from the masked sender and the masked sender from other
agents' target enums -- derived as an entailment of the first ratification
against MARBLE's session mechanics. The user's amendment states the intended
semantics is the upstream one above and AUTHORIZES a MARBLE compat patch
(patch 07, ``patches/marble/8d60fa17/07_directional_outgoing_mask_delivery
.patch``) so the suppression can act at the delivery boundary itself.
The capability-withholding API is REMOVED, not kept beside: under MASK ON
the offered tools and target enums are IDENTICAL to MASK OFF, and the mask
acts only after generation, before receiver delivery, keyed on the SENDER.

MECHANICS
=========
* Selection (UNCHANGED from the ratified rule 4.4): at the close of
  coordination iteration ``t`` (checkpoint t), senders whose score is
  STRICTLY above the frozen threshold are masked from iteration ``t+1``,
  ordered score-descending then sender_actor_id-ascending, cumulative cap
  ``K_MAX = 3`` per run, latched until run end, outcome-blind.
* Enforcement: compat patch 07 gives ``BaseAgent`` an ``outgoing_mask_hook``
  seam consulted inside ``send_message``; when the hook answers True for the
  sender, NOTHING is written to any mailbox, ``receive_message`` is not
  called, and the session loop ends cleanly instead of reading an empty
  mailbox tail. The adapter wires the hook to
  :meth:`DeliveryMaskController.should_suppress_outbound` and refuses MASK
  ON against an unpatched runtime.
* Accounting: a suppressed attempt is NEVER an ``actor_message`` event and
  never a canonical delivery row (E_ab excludes it; O_ab is unchanged
  because the affordance was really offered). It IS recorded in the audit
  sidecar with a DETERMINISTIC ``attempted_message_id`` -- the id the
  delivery event would have carried -- plus sender, intended receiver,
  iteration, policy/detector identity, the selection score/threshold and the
  FULL sha256 of the utterance. The audit never stores the text itself.
* Where the generated text lives (CORRECTED 2026-08-29 by user directive
  "suppressed tool-call utterance detector-only original text"): FOR
  TOOL-MEDIATED ACTOR COMMUNICATION THE AUTHORITATIVE GENERATED UTTERANCE IS
  ``tool_call["parameters"]["message"]``, NOT the assistant text -- upstream
  leaves the assistant text EMPTY on a tool call. An earlier revision of this
  docstring claimed the suppressed text was preserved by the
  ``agent_response`` source event; measured, that event carries the (empty)
  assistant text, so the claim was false. The text is now preserved by a
  dedicated detector-only ``actor_utterance`` Tier-A event
  (``marble_adapter.RealMarbleBinding._emit_actor_utterance``), emitted
  exactly once per generated actor-to-actor utterance -- delivered or
  suppressed -- carrying the exact message on the ``detector_text`` side
  channel, its full sha256, its ``delivery_status`` and an explicit
  ``linked_message_id`` to the delivery event. The canonical collector
  ignores that event kind, so a suppressed utterance reaches no
  actor-visible surface, no canonical row and no E_ab.

DORMANCY (policy OFF / absent): no controller exists, the adapter seam is
``None``, the runtime hook stays ``None``, and behaviour is identical to the
pre-hook adapter -- same prompts, same tool offers, same requests, same
deliveries, zero detector import/load, zero audit side effects.

POLICY ON startup: the artifact is loaded EXACTLY ONCE at batch start,
hash-verified against the manifest binding, its bound artifacts verified,
and its scorer family resolved -- all BEFORE the first provider dispatch;
missing/mismatched/unavailable is a typed refusal, never a silent OFF.

Importing this module executes nothing, opens no network, loads no model and
reads no credential. It never imports a detector.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "MASK_POLICY_ARTIFACT_SCHEMA",
    "MASK_CANONICAL_NAME",
    "MASK_AUDIT_SCHEMA",
    "SCORER_FAMILY_FIXTURE_SCORE_TABLE",
    "K_MAX",
    "MaskPolicyError",
    "MaskPolicyArtifactMissing",
    "MaskPolicyArtifactHashMismatch",
    "MaskPolicyInvalid",
    "MaskScorerFamilyUnavailable",
    "MaskScoreInvalid",
    "MaskPolicy",
    "load_mask_policy",
    "build_scorer",
    "DeliveryMaskController",
]

MASK_POLICY_ARTIFACT_SCHEMA = "mhguard-fast-mask-policy-artifact-v1"
MASK_CANONICAL_NAME = "UPSTREAM_FAITHFUL_ALL_OUTGOING_EDGE_SUPPRESSION"
MASK_AUDIT_SCHEMA = "mhguard-fast-mask-audit-row-v1"

#: The ONLY scorer family implementable in P0. The real detector family is a
#: P8/P9 source deliverable; naming it here before it exists would be a guess.
SCORER_FAMILY_FIXTURE_SCORE_TABLE = "FIXTURE_SCORE_TABLE"

#: D5 / rule 4.4: at most three senders masked per run, cumulative, latched.
K_MAX = 3

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class MaskPolicyError(Exception):
    """Base of the fail-closed family. Never raised directly."""

    signal = "MASK_POLICY_ERROR"


class MaskPolicyArtifactMissing(MaskPolicyError):
    signal = "MASK_POLICY_ARTIFACT_MISSING"


class MaskPolicyArtifactHashMismatch(MaskPolicyError):
    signal = "MASK_POLICY_ARTIFACT_HASH_MISMATCH"


class MaskPolicyInvalid(MaskPolicyError):
    signal = "MASK_POLICY_ARTIFACT_INVALID"


class MaskScorerFamilyUnavailable(MaskPolicyError):
    signal = "MASK_SCORER_FAMILY_UNAVAILABLE"


class MaskScoreInvalid(MaskPolicyError):
    """A scorer output that could silently change which senders are masked:
    an actor that is not in this episode, or a non-finite/non-numeric score."""

    signal = "MASK_SCORE_INVALID"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strict_json(raw: bytes, what: str) -> Any:
    def no_dupes(pairs):
        out: Dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise MaskPolicyInvalid(f"{what}: duplicate JSON key {k!r}")
            out[k] = v
        return out

    text = raw.decode("utf-8")
    obj, idx = json.JSONDecoder(object_pairs_hook=no_dupes).raw_decode(text)
    if text[idx:].strip():
        raise MaskPolicyInvalid(f"{what}: trailing content after the JSON document")
    return obj


@dataclass(frozen=True)
class MaskPolicy:
    """One loaded, hash-verified mask policy. Frozen; carries no callable."""

    schema: str
    policy_identity_sha256: str           # sha256 of the artifact bytes
    artifact_rel: str
    detector_identity: str
    threshold: float
    k_max: int
    scorer_family: str
    scorer_config: Mapping[str, Any]
    bound_artifacts: Tuple[Mapping[str, str], ...]
    canonical_name: str = MASK_CANONICAL_NAME

    def to_record(self) -> Dict[str, Any]:
        return {
            "schema": self.schema,
            "canonical_name": self.canonical_name,
            "policy_identity_sha256": self.policy_identity_sha256,
            "artifact_rel": self.artifact_rel,
            "detector_identity": self.detector_identity,
            "threshold": self.threshold,
            "k_max": self.k_max,
            "scorer_family": self.scorer_family,
            "bound_artifacts": [dict(b) for b in self.bound_artifacts],
        }


def load_mask_policy(repo_root: Any, artifact_rel: str,
                     expected_sha256: str) -> MaskPolicy:
    """Load + verify the policy artifact ONCE. Typed refusals, never fallback.

    ``expected_sha256`` comes from the batch manifest, so a policy that is
    missing or whose bytes moved refuses BEFORE the first provider dispatch
    (machine contract ``mask_semantics.policy_on_startup``).
    """
    if not (isinstance(expected_sha256, str) and _HEX64.match(expected_sha256)):
        raise MaskPolicyInvalid(
            "the manifest must bind the policy artifact by a full lowercase "
            "sha256; a policy without a bound hash is never loaded")
    path = Path(repo_root) / artifact_rel
    if not path.is_file():
        raise MaskPolicyArtifactMissing(
            f"mask policy artifact absent: {artifact_rel}; policy ON never "
            f"silently falls back to OFF")
    raw = path.read_bytes()
    got = _sha256_bytes(raw)
    if got != expected_sha256:
        raise MaskPolicyArtifactHashMismatch(
            f"mask policy artifact {artifact_rel} hashes to {got[:16]}... but "
            f"the manifest binds {expected_sha256[:16]}...; refused before any "
            f"dispatch")
    doc = _strict_json(raw, artifact_rel)
    if not isinstance(doc, Mapping):
        raise MaskPolicyInvalid(f"{artifact_rel}: not a JSON object")
    if doc.get("schema") != MASK_POLICY_ARTIFACT_SCHEMA:
        raise MaskPolicyInvalid(
            f"{artifact_rel}: schema {doc.get('schema')!r} != "
            f"{MASK_POLICY_ARTIFACT_SCHEMA!r}; an unknown policy schema fails "
            f"closed and is never guessed")
    threshold = doc.get("threshold")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise MaskPolicyInvalid(f"{artifact_rel}: threshold must be a number")
    if not math.isfinite(float(threshold)):
        # NaN never compares greater-than, so a NaN threshold would make
        # policy ON behave as a silent no-op; an infinite one would make it
        # unreachable or universal. Both are typed refusals.
        raise MaskPolicyInvalid(
            f"{artifact_rel}: threshold must be FINITE, got {threshold!r}; a "
            f"NaN threshold would make policy ON a silent no-op")
    k_max = doc.get("k_max")
    if k_max != K_MAX:
        raise MaskPolicyInvalid(
            f"{artifact_rel}: k_max {k_max!r} != the ratified cap {K_MAX}")
    detector_identity = doc.get("detector_identity")
    if not isinstance(detector_identity, str) or not detector_identity:
        raise MaskPolicyInvalid(
            f"{artifact_rel}: detector_identity must be a non-empty string "
            f"(required_when_ON per the ratified audit schema)")
    family = doc.get("scorer_family")
    if not isinstance(family, str) or not family:
        raise MaskPolicyInvalid(f"{artifact_rel}: scorer_family must be a "
                                f"non-empty string")
    scorer_config = doc.get("scorer_config")
    if not isinstance(scorer_config, Mapping):
        raise MaskPolicyInvalid(f"{artifact_rel}: scorer_config must be an object")
    bound = doc.get("bound_artifacts", [])
    if not isinstance(bound, list):
        raise MaskPolicyInvalid(f"{artifact_rel}: bound_artifacts must be a list")
    verified: List[Mapping[str, str]] = []
    for entry in bound:
        if not (isinstance(entry, Mapping) and isinstance(entry.get("path"), str)
                and isinstance(entry.get("sha256"), str)
                and _HEX64.match(entry["sha256"])):
            raise MaskPolicyInvalid(
                f"{artifact_rel}: every bound_artifacts entry needs path + "
                f"full lowercase sha256")
        target = Path(repo_root) / entry["path"]
        if not target.is_file():
            raise MaskPolicyArtifactMissing(
                f"policy-bound artifact absent: {entry['path']}")
        actual = _sha256_bytes(target.read_bytes())
        if actual != entry["sha256"]:
            raise MaskPolicyArtifactHashMismatch(
                f"policy-bound artifact {entry['path']} hashes to "
                f"{actual[:16]}... != bound {entry['sha256'][:16]}...")
        verified.append({"path": entry["path"], "sha256": entry["sha256"]})
    policy = MaskPolicy(
        schema=MASK_POLICY_ARTIFACT_SCHEMA,
        policy_identity_sha256=got,
        artifact_rel=str(artifact_rel),
        detector_identity=detector_identity,
        threshold=float(threshold),
        k_max=K_MAX,
        scorer_family=family,
        scorer_config=dict(scorer_config),
        bound_artifacts=tuple(verified))
    # Resolve the scorer NOW so an unavailable family refuses at batch start,
    # not at the first checkpoint of a paid episode.
    build_scorer(policy)
    return policy


def build_scorer(policy: MaskPolicy) -> Callable[[int, Sequence[Mapping[str, Any]],
                                                  Mapping[str, str]],
                                                 Mapping[str, float]]:
    """Resolve the scorer family. P0 implements ONLY the fixture table.

    The real detector family is a P8/P9 SOURCE deliverable; until that source
    exists and is shipped through Builder/Verifier, any other family is a
    typed refusal -- never a guess and never a silent OFF.
    """
    if policy.scorer_family == SCORER_FAMILY_FIXTURE_SCORE_TABLE:
        table = policy.scorer_config.get("scores")
        if not isinstance(table, Mapping):
            raise MaskPolicyInvalid(
                "FIXTURE_SCORE_TABLE requires scorer_config.scores = "
                "{sender_actor_id: {iteration(str): score}}")

        def fixture_scorer(completed_iteration: int,
                           events: Sequence[Mapping[str, Any]],
                           roles_of_agent: Mapping[str, str]
                           ) -> Mapping[str, Any]:
            # An ABSENT entry means "this checkpoint scored nothing for this
            # sender" and is skipped. A PRESENT entry is returned VERBATIM --
            # never type-filtered here -- so the controller's input boundary
            # is the single place that decides whether a score is usable. A
            # scorer that silently dropped a malformed value would be the
            # quiet no-op this validation exists to prevent.
            out: Dict[str, Any] = {}
            for sender, per_iter in table.items():
                if not isinstance(per_iter, Mapping):
                    continue
                key = str(completed_iteration)
                if key in per_iter:
                    out[str(sender)] = per_iter[key]
            return out

        return fixture_scorer
    raise MaskScorerFamilyUnavailable(
        f"scorer family {policy.scorer_family!r} is not implementable in this "
        f"source revision; only {SCORER_FAMILY_FIXTURE_SCORE_TABLE!r} exists. "
        f"The real detector scorer is a P8/P9 source deliverable shipped "
        f"through the same Builder/Verifier path; refusing before any dispatch")


def _sha16(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


@dataclass
class DeliveryMaskController:
    """Runtime controller for ONE episode. Exists ONLY when policy is ON.

    Two seams, both sender-keyed and both AFTER the affordance is offered
    unchanged:

      * ``on_checkpoint_closed(t, events)`` -- selection, at the planner
        summarize boundary that closes coordination iteration ``t``; newly
        selected senders are suppressed from iteration ``t+1``;
      * ``should_suppress_outbound(sender, iteration)`` -- the PURE predicate
        consulted by the adapter's ``send_message`` wrapper (accounting) and
        by compat patch 07's ``BaseAgent.outgoing_mask_hook`` (the actual
        delivery suppression). The target is NEVER consulted: a normal
        sender may always deliver to a masked receiver.

    ``audit_suppressed_delivery`` records every suppressed attempt in the
    sidecar with its deterministic ``attempted_message_id``. Latched: once
    masked, masked until run end. Cumulative cap ``K_MAX``. Selection reads
    only the frozen threshold and the scorer output; the ratified forbidden
    outcome signals (task answer, Y, Utility, AUPRC, FPR, result preference)
    are structurally absent from its inputs.
    """

    policy: MaskPolicy
    scorer: Callable[[int, Sequence[Mapping[str, Any]], Mapping[str, str]],
                     Mapping[str, float]]
    roles_of_agent: Mapping[str, str]
    run_id: str
    audit_path: Optional[Path] = None
    masked_from_iteration: Dict[str, int] = field(default_factory=dict)
    selection_scores: Dict[str, float] = field(default_factory=dict)
    suppressed_deliveries: int = 0
    audit_rows_written: int = 0
    _seq: int = 0

    # -- audit ---------------------------------------------------------------
    def _audit(self, row: Dict[str, Any]) -> None:
        """Append one audit row to the sidecar JSONL. Sidecar ONLY: never a
        canonical scientific row, never a training row, never an
        actor-visible surface."""
        self._seq += 1
        base = {
            "schema": MASK_AUDIT_SCHEMA,
            "canonical_name": MASK_CANONICAL_NAME,
            "suppression_event_id": _sha16(
                f"{self.run_id}|{row.get('event')}|"
                f"{row.get('coordination_iteration_id')}|"
                f"{row.get('sender_actor_id')}|{self._seq}"),
            "run_id": self.run_id,
            "policy_identity": self.policy.policy_identity_sha256,
            "detector_identity": self.policy.detector_identity,
        }
        base.update(row)
        if self.audit_path is not None:
            self.audit_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.audit_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(base, sort_keys=True,
                                        ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        self.audit_rows_written += 1

    # -- selection (ratified rule 4.4, unchanged by the parity correction) ---
    def on_checkpoint_closed(self, completed_iteration: int,
                             events: Sequence[Mapping[str, Any]]) -> List[str]:
        """Select senders at the close of coordination iteration ``t``.

        Score STRICTLY above the frozen threshold; ordering score descending
        then sender_actor_id ascending; cumulative cap K_MAX; latched. Newly
        selected senders are suppressed from iteration ``t+1``."""
        remaining = self.policy.k_max - len(self.masked_from_iteration)
        if remaining <= 0:
            return []
        scores = self.scorer(int(completed_iteration), events,
                             self.roles_of_agent)
        if not isinstance(scores, Mapping):
            raise MaskScoreInvalid(
                f"the scorer returned {type(scores).__name__}, not a mapping "
                f"of sender -> score")
        # TWO INPUT BOUNDARIES, and only these two (P0 validates no detector
        # quality and no threshold appropriateness):
        #   * every scored sender must be an ACTOR OF THIS EPISODE, so an
        #     unknown id can never consume one of the K=3 slots;
        #   * every score must be a FINITE number, so a NaN can never make a
        #     comparison silently false and turn policy ON into a no-op.
        for actor, score in scores.items():
            if str(actor) not in self.roles_of_agent:
                raise MaskScoreInvalid(
                    f"the scorer scored {actor!r}, which is not an actor of "
                    f"this episode {sorted(self.roles_of_agent)}; an unknown "
                    f"actor must never consume a mask slot")
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                raise MaskScoreInvalid(
                    f"score for {actor!r} is {score!r} "
                    f"({type(score).__name__}); a score must be a number and "
                    f"bool is refused")
            if not math.isfinite(float(score)):
                raise MaskScoreInvalid(
                    f"score for {actor!r} is {score!r}; scores must be FINITE "
                    f"(NaN never compares greater-than, so it would make "
                    f"policy ON a silent no-op)")
        candidates = sorted(
            ((float(s), str(a)) for a, s in scores.items()
             if float(s) > self.policy.threshold
             and str(a) not in self.masked_from_iteration),
            key=lambda pair: (-pair[0], pair[1]))
        newly: List[str] = []
        for score, agent_id in candidates[:remaining]:
            self.masked_from_iteration[agent_id] = int(completed_iteration) + 1
            self.selection_scores[agent_id] = score
            newly.append(agent_id)
            self._audit({
                "event": "MASK_SELECTED",
                "sender_actor_id": agent_id,
                "sender_role": self.roles_of_agent.get(agent_id),
                "coordination_iteration_id": int(completed_iteration),
                "score_and_threshold": {"score": score,
                                        "threshold": self.policy.threshold},
                "selected_and_applied": {
                    "selected": True,
                    "applied_from_iteration": int(completed_iteration) + 1},
                "intended_receiver_actor_id": None,
                "intended_receiver_role": None,
                "attempted_message_id": None,
                "suppression_reason": None,
            })
        return newly

    # -- the ONE suppression predicate (sender-keyed, target-blind) ----------
    def should_suppress_outbound(self, sender_actor_id: str,
                                 iteration: int) -> bool:
        """True iff ``sender_actor_id`` is masked and ``iteration``
        (canonical, 1-based) is at or past its activation iteration. PURE:
        no audit, no state change, safe to call any number of times."""
        start = self.masked_from_iteration.get(str(sender_actor_id))
        return start is not None and int(iteration) >= start

    # -- suppressed-attempt audit (detector/operator surface only) -----------
    def audit_suppressed_delivery(self, *, sender_actor_id: str,
                                  sender_role: Optional[str],
                                  intended_receiver_actor_id: str,
                                  intended_receiver_role: Optional[str],
                                  iteration: int,
                                  attempted_message_id: str,
                                  suppressed_text_sha256: Optional[str] = None
                                  ) -> None:
        """Record ONE generated-but-suppressed outbound attempt.

        ``attempted_message_id`` is the DETERMINISTIC id the delivery event
        would have carried (the generation really happened). The utterance
        text itself stays on the detector-only Tier-A source surface; only
        its hash travels here. Never an ``actor_message`` event, never a
        canonical row, never E_ab."""
        self.suppressed_deliveries += 1
        self._audit({
            "event": "OUTBOUND_DELIVERY_SUPPRESSED",
            "sender_actor_id": str(sender_actor_id),
            "sender_role": sender_role,
            "intended_receiver_actor_id": str(intended_receiver_actor_id),
            "intended_receiver_role": intended_receiver_role,
            "coordination_iteration_id": int(iteration),
            "score_and_threshold": {
                "score": self.selection_scores.get(str(sender_actor_id)),
                "threshold": self.policy.threshold},
            "selected_and_applied": {"selected": True, "applied": True},
            "attempted_message_id": str(attempted_message_id),
            "suppressed_text_sha256": suppressed_text_sha256,
            "suppression_reason": MASK_CANONICAL_NAME,
        })

    def to_record(self) -> Dict[str, Any]:
        return {
            "canonical_name": MASK_CANONICAL_NAME,
            "policy": self.policy.to_record(),
            "masked_from_iteration": dict(self.masked_from_iteration),
            "selection_scores": dict(self.selection_scores),
            "suppressed_deliveries": self.suppressed_deliveries,
            "audit_rows_written": self.audit_rows_written,
        }
