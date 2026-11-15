"""Pre-dispatch cost reservation arithmetic (R22-5B1 seam S5).

WHY THIS MODULE EXISTS
======================

Before R22-5B1 the budget guarantee was **fail-open on the first overrun**.
Measured at Commit I ``5d27bcaf86b0e21356fcc2957e5d0e7755b9c1b6``:
``UsageLedgerV2.record(...)`` is called at ``runtime_binding.py:455-460``,
**fifty-five lines after** ``self.provider.generate(request)`` at ``:400``.
Every accounting decision therefore evaluated *after* the billed call had
already been sent. The honest statement of the old guarantee is "over budget
by at most one call", not "never over budget" -- and
``docs/phase2/MODEL_PROVIDER_CONTRACT.md:323-325`` overstated it. That
sentence is corrected by
``docs/phase2/R22_5B1_RUNTIME_SEAM_CLOSURE.md``; the code correction is here.

This module supplies the arithmetic for a reservation taken **strictly before**
a transport call. It is deliberately PURE:

* no ``os`` import, no environment access, no credential access;
* no filesystem access, no ``fcntl``, no ``open()``;
* no HTTP library, no socket, no network of any kind;
* no I/O at all -- every function is a total function of its arguments.

That purity is not decoration. ``src/phase2/providers/`` carries an AST-scanned
invariant (``tests/phase2/test_v2_provider_scaffold.py``) that no module in the
package may import a network library, ``subprocess``, or ``os``. Durable,
lock-protected, cross-process ledger state therefore lives OUTSIDE this package
in ``src/phase2/provider_execution_contract.py``, which is allowed to touch the
filesystem. Keeping the split means adding budget enforcement did not weaken the
package invariant it had to coexist with.

THE FAIL-CLOSED TOKEN BOUND
===========================

There is no exact tokenizer available offline. MEASURED, not assumed:
``tiktoken`` is ABSENT from the ``masguard`` environment (``find_spec`` returns
None), no BPE cache exists (``TIKTOKEN_CACHE_DIR`` and ``DATA_GYM_CACHE_DIR``
unset, ``~/.cache/tiktoken`` absent), and installing it would require network
access this stage forbids. The repository's own token counter on the MARBLE
path is stubbed to constant zero by design
(``src/phase2/marble_adapter.py:605-606``,
``docs/phase2/R22_5_PROVIDER_COST_ENVELOPE.md:131-133``).

So the bound is computed WITHOUT a tokenizer, and it is an OVER-estimate by
construction:

    reserved_prompt_tokens     = total UTF-8 bytes of every string in the
                                 payload
                               + PER_MESSAGE_TOKEN_OVERHEAD * n_messages
                               + PER_REQUEST_TOKEN_OVERHEAD
    reserved_completion_tokens = request.requested_max_output_tokens
    reserved_usd               = (prompt * input_price
                                  + completion * output_price) / 1e6

The completion half is EXACT rather than assumed: ``call_parameters.py:44``
sets ``MAX_NEW_TOKENS_CEILING = 2048`` and ``base.py:146-157`` enforces the
per-class caps by **refusal, never clamping**, strictly before transport. A
response therefore cannot exceed the number reserved for it.

The prompt half rests on a structural property of byte-level BPE: when the base
vocabulary contains all 256 single bytes, merges only ever *reduce* the token
count, so ``tokens <= utf8_bytes`` always. That property was verified BY
EXECUTION on the locally cached Llama-3.1 byte-level BPE (vocab 128256, loaded
from a local file with no network and no weights) over seven varied samples --
ASCII SQL, a 1000-character run, CJK, Korean, emoji, JSON-with-whitespace and
the empty string -- with ZERO violations.

HONEST BOUND, recorded rather than smoothed over: that verification used
Llama-3.1's BPE, not OpenAI's ``o200k_base``, because ``tiktoken`` is absent.
For ``o200k_base`` specifically the inequality is a STRUCTURAL ARGUMENT and is
**UNMEASURED HERE**. The bound over-estimates English text by roughly 4x, which
is the entire point: it can never under-count. Against a USD 5.00 ceiling with a
computed instrument ceiling of USD 0.58 and an expected spend of USD 0.014, a
4x-conservative bound stays far inside the ceiling and will not spuriously deny
the qualification.

WHAT A RESERVATION IS NOT
=========================

A reservation is not an approval, not a credential, not a phase gate and not
permission to call a provider. It bounds spend and nothing else.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .contract import ProviderContractViolation

__all__ = [
    "HARD_COST_CEILING_USD",
    "PER_MESSAGE_TOKEN_OVERHEAD",
    "PER_REQUEST_TOKEN_OVERHEAD",
    "ConfirmedPricing",
    "CONFIRMED_PRICING",
    "CostReservationError",
    "BudgetCeilingExceeded",
    "PricingUnavailable",
    "Reservation",
    "confirmed_pricing_for",
    "payload_utf8_bytes",
    "fail_closed_prompt_token_upper_bound",
    "reserve_worst_case",
]


#: Ratified hard ceiling (user decision D8). A run may never exceed it.
HARD_COST_CEILING_USD = 5.00

#: Chat-envelope framing that is not inside any message string (role tokens,
#: separators). Deliberately generous: a reservation may over-count freely and
#: may never under-count.
PER_MESSAGE_TOKEN_OVERHEAD = 8

#: Per-request framing (model field, priming tokens, JSON scaffolding).
PER_REQUEST_TOKEN_OVERHEAD = 32


class CostReservationError(ProviderContractViolation):
    """A reservation could not be computed or taken. Fail closed."""


class BudgetCeilingExceeded(CostReservationError):
    """The worst-case cost of this request would cross the hard ceiling.

    Raised STRICTLY BEFORE the transport call, so the request is never sent
    and never billed.
    """


class PricingUnavailable(CostReservationError):
    """No confirmed price exists for this model snapshot.

    Fail closed: an unpriced model can never be dispatched, because an
    unpriced call cannot be bounded.
    """


@dataclass(frozen=True)
class ConfirmedPricing:
    """A price transcribed from a named, dated source -- never invented.

    ``usd_per_1m_prompt_tokens`` / ``usd_per_1m_completion_tokens`` are the
    standard (non-batch) rates. No cached-input credit and no batch discount
    are assumed anywhere: assuming a discount would make the bound optimistic,
    and an optimistic cost bound is not a bound.
    """

    model_snapshot: str
    usd_per_1m_prompt_tokens: float
    usd_per_1m_completion_tokens: float
    pricing_source: str
    access_date: str
    tier: str
    cached_input_credit_assumed: bool
    batch_discount_assumed: bool
    provenance: str

    def usd_for(self, prompt_tokens: int, completion_tokens: int) -> float:
        if prompt_tokens < 0 or completion_tokens < 0:
            raise CostReservationError(
                f"token counts must be non-negative, got "
                f"prompt={prompt_tokens} completion={completion_tokens}")
        return ((prompt_tokens * self.usd_per_1m_prompt_tokens
                 + completion_tokens * self.usd_per_1m_completion_tokens)
                / 1_000_000.0)


#: Confirmed prices, keyed by EXACT DATED SNAPSHOT. A bare alias such as
#: "gpt-4o-mini" is deliberately absent: ``profiles.py:201-203`` already calls
#: an undated alias a config error, and an alias cannot be priced because the
#: model behind it can change without notice.
CONFIRMED_PRICING: Mapping[str, ConfirmedPricing] = {
    "gpt-4o-mini-2024-07-18": ConfirmedPricing(
        model_snapshot="gpt-4o-mini-2024-07-18",
        usd_per_1m_prompt_tokens=0.15,
        usd_per_1m_completion_tokens=0.60,
        pricing_source="https://developers.openai.com/api/docs/pricing",
        access_date="2026-08-19",
        tier="standard_non_batch",
        cached_input_credit_assumed=False,
        batch_discount_assumed=False,
        provenance="docs/phase2/R22_5_PROVIDER_COST_ENVELOPE.md:149-158",
    ),
}


def confirmed_pricing_for(model_snapshot: str) -> ConfirmedPricing:
    """Return the confirmed price, or fail closed.

    There is no default price and no fallback price. An unknown snapshot is a
    refusal, never an assumption.
    """
    pricing = CONFIRMED_PRICING.get(model_snapshot)
    if pricing is None:
        raise PricingUnavailable(
            f"no confirmed price for model snapshot {model_snapshot!r}: a "
            f"call that cannot be priced cannot be bounded, so it is refused "
            f"before dispatch. Known snapshots: "
            f"{sorted(CONFIRMED_PRICING)}")
    return pricing


def payload_utf8_bytes(payload: Any) -> int:
    """Total UTF-8 byte length of EVERY string reachable in ``payload``.

    Walks the whole structure -- nested dicts, lists and tuples, keys as well
    as values -- because a bound that skipped any branch would not be a bound.
    Non-string scalars are measured through ``str()`` so that numbers and
    booleans still contribute rather than silently counting zero.
    """
    if isinstance(payload, str):
        return len(payload.encode("utf-8"))
    if isinstance(payload, Mapping):
        total = 0
        for key, value in payload.items():
            total += payload_utf8_bytes(key)
            total += payload_utf8_bytes(value)
        return total
    if isinstance(payload, (list, tuple)):
        return sum(payload_utf8_bytes(item) for item in payload)
    if payload is None:
        return 0
    if isinstance(payload, (bytes, bytearray)):
        return len(payload)
    return len(str(payload).encode("utf-8"))


def _message_count(payload: Any) -> int:
    if isinstance(payload, Mapping):
        messages = payload.get("messages")
        if isinstance(messages, Sequence) and not isinstance(messages, str):
            return len(messages)
    return 0


def fail_closed_prompt_token_upper_bound(payload: Any) -> int:
    """An upper bound on prompt tokens that can never under-count.

    See the module docstring for the structural argument and for the honest
    statement of what was and was not measured.
    """
    return (payload_utf8_bytes(payload)
            + PER_MESSAGE_TOKEN_OVERHEAD * _message_count(payload)
            + PER_REQUEST_TOKEN_OVERHEAD)


@dataclass(frozen=True)
class Reservation:
    """A worst-case cost bound taken before a transport call.

    ``reserved_usd`` is what the caller must hold against the ceiling until the
    real usage is known. ``actual_usd`` is filled in only after a typed
    response arrives; the difference is released.
    """

    model_snapshot: str
    reserved_prompt_tokens: int
    reserved_completion_tokens: int
    reserved_usd: float
    pricing: ConfirmedPricing
    estimator: str = "utf8_byte_upper_bound_v1"
    tokenizer_used: None = None

    def actual_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """Cost of the usage the provider actually reported."""
        return self.pricing.usd_for(prompt_tokens, completion_tokens)


def reserve_worst_case(payload: Any, *, model_snapshot: str,
                       requested_max_output_tokens: int,
                       already_committed_usd: float = 0.0,
                       hard_ceiling_usd: float = HARD_COST_CEILING_USD,
                       enforce_ceiling: bool = True,
                       ) -> Reservation:
    """Compute and check a worst-case reservation. Raises before dispatch.

    ``already_committed_usd`` is everything the ledger has already spent or is
    holding. If this request's worst case would push the total past the
    ceiling under enforce_ceiling=True, ``BudgetCeilingExceeded`` is raised and the caller must not
    dispatch -- which is the whole point of computing it here rather than
    after the response.
    """
    if requested_max_output_tokens < 0:
        raise CostReservationError(
            "requested_max_output_tokens must be non-negative, got "
            f"{requested_max_output_tokens}")
    if hard_ceiling_usd <= 0:
        raise CostReservationError(
            f"hard ceiling must be positive, got {hard_ceiling_usd}")

    pricing = confirmed_pricing_for(model_snapshot)
    prompt_tokens = fail_closed_prompt_token_upper_bound(payload)
    completion_tokens = int(requested_max_output_tokens)
    reserved_usd = pricing.usd_for(prompt_tokens, completion_tokens)

    projected = already_committed_usd + reserved_usd
    if enforce_ceiling and projected > hard_ceiling_usd:
        raise BudgetCeilingExceeded(
            f"worst-case cost of this request is USD {reserved_usd:.6f} "
            f"(prompt<={prompt_tokens} tok, completion<={completion_tokens} "
            f"tok, {model_snapshot}); already committed USD "
            f"{already_committed_usd:.6f}; projected USD {projected:.6f} "
            f"exceeds the hard ceiling USD {hard_ceiling_usd:.2f}. REFUSED "
            f"BEFORE DISPATCH: the request was not sent and was not billed")

    return Reservation(
        model_snapshot=model_snapshot,
        reserved_prompt_tokens=prompt_tokens,
        reserved_completion_tokens=completion_tokens,
        reserved_usd=reserved_usd,
        pricing=pricing,
    )
