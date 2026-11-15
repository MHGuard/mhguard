"""Usage accounting v2 — NEW successor module closing gap-audit finding **i**.

The 1st-scaffold ledger (``src/phase2/providers/usage_ledger.py``, RETAINED
BYTE-IDENTICAL and never edited) coerces absent provider usage to zero at
``usage_ledger.py:200-201`` (``response.prompt_tokens or 0``) and its
``UsageLedgerEntry`` (:73-85) carries no ``usage_source``. The adversarial audit
recorded the consequence: a non-reporting endpoint is written down
byte-identically to a genuine provider-reported zero, so a token/USD hard budget
can never trip against it and every recorded total is a silent lower bound.

This successor makes the distinction STRUCTURAL rather than documentary:

* :class:`UsageObservation` carries ``usage_source`` ∈ ``provider_reported`` |
  ``locally_computed`` | ``absent`` and REFUSES the contradiction — an
  ``absent`` observation may not carry numbers, and a reported observation may
  not carry ``None``. There is no path on which absence becomes ``0``;
* totals are split: ``prompt_tokens_total_reported`` counts only observations
  that actually reported, ``requests_with_absent_usage`` counts the rest, and
  ``totals_are_lower_bound`` is True whenever the second is non-zero, so a
  reader can never mistake an incomplete total for a complete one;
* a hard budget (requests / tokens / USD) is enforced FAIL-CLOSED. Recording an
  ``absent``-usage response against a declared TOKEN or USD budget raises
  :class:`UsageEvidenceAbsentUnderBudget` and records nothing: a budget cannot
  be enforced over unobserved consumption, and pretending otherwise is exactly
  what finding **i** describes. A request budget is still enforceable, because
  counting requests needs no provider usage report;
* ``estimated_cost_usd`` still requires :class:`ConfirmedPricing` (reused
  unchanged from the 1st scaffold — a price is a checkable fact, never
  invented).

The MD-F3 ``error_category`` enum has no member for "usage evidence absent".
This module therefore reports ``error_category: null`` plus an explicit
``proposed_error_category: "usage_evidence_absent"`` and
``enum_extension_status: "PROPOSED_PENDING_USER_RATIFICATION"``. Silently
reusing ``budget_exhausted`` would misname the event; inventing an enum member
would be an unapproved contract change.

No API call, no network, no environment read, no cost incurred here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

try:  # imported as phase2.providers.usage_accounting_v2 (src/ on sys.path)
    from .contract import GenerationResponse, USAGE_SOURCES
    from .usage_ledger import ConfirmedPricing, PricingNotConfirmedError
except ImportError:  # pragma: no cover - src/phase2 itself on sys.path
    from providers.contract import GenerationResponse, USAGE_SOURCES  # type: ignore
    from providers.usage_ledger import (ConfirmedPricing,  # type: ignore
                                        PricingNotConfirmedError)

#: Sources that constitute an actual usage OBSERVATION (numbers exist).
REPORTING_USAGE_SOURCES = ("provider_reported", "locally_computed")
ABSENT_USAGE_SOURCE = "absent"


class UsageEvidenceContradiction(ValueError):
    """The usage source and the numbers disagree — e.g. ``usage_source
    'absent'`` carrying token counts, or a reporting source carrying ``None``.
    Fail closed: an ambiguous usage record is worse than none."""


class DuplicateRequestIdError(ValueError):
    """Two ledger entries claim one ``request_id`` (repair pass).

    Every other identity in this programme — ``event_id``, ``logical_order``,
    ``InputDecl`` names, ``EdgeMask`` edges, score keys — was hardened against
    exactly this collapse; the ledger key was not, so the same request could
    be counted twice (or two different requests counted as one) and both the
    request count and the token totals would be wrong with nothing saying so.
    Uniqueness is enforced ACROSS profiles: one request cannot be billed to
    two books.
    """


class UsageBudgetBlockedV2(Exception):
    """Structured BLOCKED refusal (MD-F3 ``budget_exhausted``). The request was
    NOT recorded. ``blocked`` carries the machine-readable payload."""

    def __init__(self, blocked: dict[str, Any]) -> None:
        self.blocked = blocked
        super().__init__(
            f"BLOCKED {blocked.get('error_category')} for profile "
            f"{blocked.get('profile_id')!r}: {blocked.get('reason')}")


class UsageEvidenceAbsentUnderBudget(Exception):
    """A hard TOKEN or USD budget is declared but the response reported no
    usage. Fail closed: nothing is recorded, and the caller must treat the run
    as BLOCKED. This is finding **i** made structural — the 1st scaffold would
    have recorded ``0`` here and kept going."""

    REASON_CODE = "USAGE_EVIDENCE_ABSENT_UNDER_HARD_BUDGET"

    def __init__(self, blocked: dict[str, Any]) -> None:
        self.blocked = blocked
        super().__init__(
            f"BLOCKED {self.REASON_CODE} for profile "
            f"{blocked.get('profile_id')!r}: {blocked.get('reason')}")


@dataclass(frozen=True)
class UsageObservation:
    """One request's usage, with its source. Absence is a first-class value."""

    prompt_tokens: int | None
    completion_tokens: int | None
    usage_source: str

    def __post_init__(self) -> None:
        if self.usage_source not in USAGE_SOURCES:
            raise UsageEvidenceContradiction(
                f"usage_source {self.usage_source!r} not in {USAGE_SOURCES}")
        if self.usage_source == ABSENT_USAGE_SOURCE:
            if self.prompt_tokens is not None or self.completion_tokens is not None:
                raise UsageEvidenceContradiction(
                    "usage_source='absent' cannot carry token counts: absence "
                    "is not a number and is never coerced to zero (gap-audit "
                    "finding i)")
        else:
            for name in ("prompt_tokens", "completion_tokens"):
                value = getattr(self, name)
                if value is None:
                    raise UsageEvidenceContradiction(
                        f"usage_source={self.usage_source!r} declares reported "
                        f"usage but {name} is None; record usage_source="
                        "'absent' instead of a missing number")
                if isinstance(value, bool) or not isinstance(value, int):
                    raise UsageEvidenceContradiction(f"{name} must be an int")
                if value < 0:
                    raise UsageEvidenceContradiction(f"{name} must be >= 0")

    @property
    def reported(self) -> bool:
        return self.usage_source in REPORTING_USAGE_SOURCES

    @property
    def total_tokens(self) -> int | None:
        if not self.reported:
            return None
        return int(self.prompt_tokens) + int(self.completion_tokens)

    @classmethod
    def from_response(cls, response: GenerationResponse) -> "UsageObservation":
        """Read a provider response WITHOUT coercion.

        The 1st-scaffold convenience path did ``response.prompt_tokens or 0``;
        this one preserves ``None`` and lets ``usage_source`` carry the fact.
        """
        return cls(prompt_tokens=response.prompt_tokens,
                   completion_tokens=response.completion_tokens,
                   usage_source=response.usage_source)


@dataclass(frozen=True)
class UsageLedgerEntryV2:
    """One recorded request. ``prompt_tokens``/``completion_tokens`` are
    ``None`` — never ``0`` — when the provider reported no usage."""

    profile_id: str
    request_id: str
    model_snapshot: str
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    usage_source: str
    estimated_cost_usd: float | None
    cost_basis: str

    def to_record(self) -> dict:
        return {
            "profile_id": self.profile_id,
            "request_id": self.request_id,
            "model_snapshot": self.model_snapshot,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "usage_source": self.usage_source,
            "usage_reported": self.usage_source in REPORTING_USAGE_SOURCES,
            "estimated_cost_usd": self.estimated_cost_usd,
            "cost_basis": self.cost_basis,
        }


@dataclass
class _BookV2:
    hard_budget_requests: int | None
    hard_budget_tokens: int | None
    hard_budget_usd: float | None
    pricing: ConfirmedPricing | None
    request_count: int = 0
    prompt_tokens_total_reported: int = 0
    completion_tokens_total_reported: int = 0
    estimated_cost_usd_total: float = 0.0
    requests_with_absent_usage: int = 0
    usage_source_counts: dict[str, int] = field(default_factory=dict)
    entries: list[UsageLedgerEntryV2] = field(default_factory=list)


class UsageLedgerV2:
    """Append-only per-profile usage accounting where absence is visible.

    Not a replacement of the 1st-scaffold ledger by edit: that module stays
    byte-identical and its tests keep passing. This is the successor a wiring
    stage uses, and it is the one an API-paid run would need under rule 10.
    """

    SCHEMA = "mhguard-usage-ledger-v2"

    def __init__(self) -> None:
        self._books: dict[str, _BookV2] = {}
        #: request_id -> profile_id, ledger-wide. Uniqueness is checked before
        #: anything is written, so a rejected duplicate records NOTHING.
        self._request_ids: dict[str, str] = {}

    # ---- registration ---------------------------------------------------
    def register_profile(self, profile_id: str, *,
                         hard_budget_requests: int | None = None,
                         hard_budget_tokens: int | None = None,
                         hard_budget_usd: float | None = None,
                         pricing: ConfirmedPricing | None = None) -> None:
        if profile_id in self._books:
            raise ValueError(f"profile {profile_id!r} already registered "
                             "(budgets are set once, not renegotiated mid-run)")
        if hard_budget_usd is not None and pricing is None:
            raise PricingNotConfirmedError(
                f"profile {profile_id!r} declares hard_budget_usd="
                f"{hard_budget_usd} but no confirmed pricing exists: a USD "
                "budget cannot be enforced over invented costs — refusing "
                "(fail-closed), not estimating")
        for name, value in (("hard_budget_requests", hard_budget_requests),
                            ("hard_budget_tokens", hard_budget_tokens),
                            ("hard_budget_usd", hard_budget_usd)):
            if value is not None and value < 0:
                raise ValueError(f"{name} must be >= 0")
        self._books[profile_id] = _BookV2(
            hard_budget_requests=hard_budget_requests,
            hard_budget_tokens=hard_budget_tokens,
            hard_budget_usd=hard_budget_usd,
            pricing=pricing)

    def _book(self, profile_id: str) -> _BookV2:
        if profile_id not in self._books:
            raise ValueError(
                f"profile {profile_id!r} is not registered in this ledger; "
                "refusing to count usage against an undeclared budget")
        return self._books[profile_id]

    # ---- recording ------------------------------------------------------
    def record(self, profile_id: str, *, request_id: str, model_snapshot: str,
               usage: UsageObservation) -> UsageLedgerEntryV2:
        """Record one request. Raises (and records NOTHING) when a hard budget
        would be exceeded, when a token/USD budget is declared and the
        provider reported no usage at all, or when ``request_id`` is not new."""
        book = self._book(profile_id)

        if not isinstance(request_id, str) or not request_id:
            raise DuplicateRequestIdError(
                "request_id must be a non-empty str: an unidentified request "
                "cannot be checked for double counting")
        if request_id in self._request_ids:
            raise DuplicateRequestIdError(
                f"request_id {request_id!r} is already recorded in this "
                f"ledger (profile {self._request_ids[request_id]!r}); "
                f"refusing to record it again. A duplicate key silently "
                f"double-counts a request or collapses two different "
                f"requests into one, and either makes every total wrong "
                f"with nothing saying so")

        if (book.hard_budget_requests is not None
                and book.request_count + 1 > book.hard_budget_requests):
            raise UsageBudgetBlockedV2({
                "status": "BLOCKED",
                "error_category": "budget_exhausted",
                "profile_id": profile_id,
                "reason": (f"recording request {book.request_count + 1} would "
                           f"exceed hard_budget_requests="
                           f"{book.hard_budget_requests}"),
                "request_count": book.request_count,
                "hard_budget_requests": book.hard_budget_requests,
                "recorded": False,
            })

        if not usage.reported and (book.hard_budget_tokens is not None
                                   or book.hard_budget_usd is not None):
            raise UsageEvidenceAbsentUnderBudget({
                "status": "BLOCKED",
                "reason_code": UsageEvidenceAbsentUnderBudget.REASON_CODE,
                "error_category": None,
                "proposed_error_category": "usage_evidence_absent",
                "enum_extension_status": "PROPOSED_PENDING_USER_RATIFICATION",
                "profile_id": profile_id,
                "request_id": request_id,
                "usage_source": usage.usage_source,
                "reason": (
                    "a token/USD hard budget is declared but the provider "
                    "reported no usage; a budget cannot be enforced over "
                    "unobserved consumption and absence is never recorded as "
                    "zero (gap-audit finding i)"),
                "hard_budget_tokens": book.hard_budget_tokens,
                "hard_budget_usd": book.hard_budget_usd,
                "recorded": False,
            })

        if (usage.reported and book.hard_budget_tokens is not None
                and (book.prompt_tokens_total_reported
                     + book.completion_tokens_total_reported
                     + int(usage.total_tokens)) > book.hard_budget_tokens):
            raise UsageBudgetBlockedV2({
                "status": "BLOCKED",
                "error_category": "budget_exhausted",
                "profile_id": profile_id,
                "reason": (
                    "recorded reported tokens would exceed hard_budget_tokens="
                    f"{book.hard_budget_tokens}"),
                "tokens_total_reported": (book.prompt_tokens_total_reported
                                          + book.completion_tokens_total_reported),
                "hard_budget_tokens": book.hard_budget_tokens,
                "recorded": False,
            })

        cost: float | None = None
        cost_basis = "no_confirmed_pricing"
        if book.pricing is not None:
            if usage.reported:
                cost = book.pricing.cost_usd(int(usage.prompt_tokens),
                                             int(usage.completion_tokens))
                cost_basis = f"confirmed_pricing:{book.pricing.pricing_source}"
                if (book.hard_budget_usd is not None
                        and book.estimated_cost_usd_total + cost > book.hard_budget_usd):
                    raise UsageBudgetBlockedV2({
                        "status": "BLOCKED",
                        "error_category": "budget_exhausted",
                        "profile_id": profile_id,
                        "reason": (
                            f"estimated cost "
                            f"{book.estimated_cost_usd_total + cost:.6f} USD "
                            f"would exceed hard_budget_usd={book.hard_budget_usd}"),
                        "estimated_cost_usd_total": book.estimated_cost_usd_total,
                        "hard_budget_usd": book.hard_budget_usd,
                        "recorded": False,
                    })
            else:
                cost_basis = "usage_absent_cost_not_computable"

        entry = UsageLedgerEntryV2(
            profile_id=profile_id,
            request_id=request_id,
            model_snapshot=model_snapshot,
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
            usage_source=usage.usage_source,
            estimated_cost_usd=cost,
            cost_basis=cost_basis)
        # Committed only here, after every refusal path above: a rejected
        # request must leave the ledger byte-identical, including this index.
        self._request_ids[request_id] = profile_id
        book.entries.append(entry)
        book.request_count += 1
        book.usage_source_counts[usage.usage_source] = (
            book.usage_source_counts.get(usage.usage_source, 0) + 1)
        if usage.reported:
            book.prompt_tokens_total_reported += int(usage.prompt_tokens)
            book.completion_tokens_total_reported += int(usage.completion_tokens)
        else:
            book.requests_with_absent_usage += 1
        if cost is not None:
            book.estimated_cost_usd_total += cost
        return entry

    def record_response(self, profile_id: str,
                        response: GenerationResponse) -> UsageLedgerEntryV2:
        """Record a provider response's usage WITHOUT coercing absence to zero."""
        return self.record(profile_id,
                           request_id=response.request_id,
                           model_snapshot=response.model_snapshot,
                           usage=UsageObservation.from_response(response))

    # ---- inspection -----------------------------------------------------
    def summary(self, profile_id: str) -> dict[str, Any]:
        book = self._book(profile_id)
        lower_bound = book.requests_with_absent_usage > 0
        return {
            "schema": self.SCHEMA,
            "profile_id": profile_id,
            "request_count": book.request_count,
            "prompt_tokens_total_reported": book.prompt_tokens_total_reported,
            "completion_tokens_total_reported": book.completion_tokens_total_reported,
            "requests_with_absent_usage": book.requests_with_absent_usage,
            "usage_source_counts": dict(book.usage_source_counts),
            "totals_are_lower_bound": lower_bound,
            "totals_interpretation": (
                "LOWER BOUND: at least one request reported no usage and is "
                "counted as a request with usage_source='absent', never as "
                "zero tokens" if lower_bound else
                "COMPLETE: every recorded request carries a reported usage "
                "observation"),
            "estimated_cost_usd_total": (
                book.estimated_cost_usd_total if book.pricing is not None else None),
            "hard_budget_requests": book.hard_budget_requests,
            "hard_budget_tokens": book.hard_budget_tokens,
            "hard_budget_usd": book.hard_budget_usd,
            "pricing_confirmed": book.pricing is not None,
            "pricing_source": (book.pricing.pricing_source
                               if book.pricing is not None else None),
        }

    def entries(self, profile_id: str) -> tuple[UsageLedgerEntryV2, ...]:
        return tuple(self._book(profile_id).entries)

    def records(self, profile_id: str) -> tuple[Mapping[str, Any], ...]:
        return tuple(e.to_record() for e in self._book(profile_id).entries)
