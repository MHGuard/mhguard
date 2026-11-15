"""Usage-ledger scaffold (MD-F5, contract Section 6). No API call exists here.

Per-profile, append-only accounting: request count, prompt/completion token
totals, per-entry model snapshot, and hard budget fields
(``hard_budget_requests`` / ``hard_budget_usd`` — the same names the draft
registry's ``usage_ledger_scaffold`` block declares). Rules enforced
fail-closed, not by warning:

* recording a request that would exceed a hard budget is REFUSED with a
  structured BLOCKED payload (``error_category: budget_exhausted``) and the
  ledger is left unchanged — the run stops honestly rather than completing
  over budget;
* ``estimated_cost_usd`` is computed ONLY from :class:`ConfirmedPricing`,
  which requires a non-null ``pricing_source`` (a price is a checkable fact,
  never invented — the draft registry deliberately carries
  ``pricing_source: null``); without confirmed pricing the cost stays None
  and a USD budget cannot be enforced, so declaring one raises
  ``PricingNotConfirmedError`` at registration time;
* the ledger contains no secret and never talks to any network: it counts
  what callers report, nothing more.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .contract import GenerationResponse


class PricingNotConfirmedError(Exception):
    """Cost arithmetic was requested without confirmed pricing. A price is a
    checkable fact confirmed against the provider's published price sheet at
    activation time — never invented, never defaulted."""


class UsageBudgetBlocked(Exception):
    """Structured BLOCKED refusal (MD-F3 ``budget_exhausted``): the request
    was NOT recorded and must not be sent. ``blocked`` carries the
    machine-readable payload."""

    def __init__(self, blocked: dict[str, Any]) -> None:
        self.blocked = blocked
        super().__init__(
            f"BLOCKED budget_exhausted for profile "
            f"{blocked.get('profile_id')!r}: {blocked.get('reason')}")


@dataclass(frozen=True)
class ConfirmedPricing:
    """Pricing confirmed against the provider's published price sheet.
    ``pricing_source`` is REQUIRED and non-empty — where the numbers came
    from is part of the fact."""

    usd_per_1m_prompt_tokens: float
    usd_per_1m_completion_tokens: float
    pricing_source: str

    def __post_init__(self) -> None:
        if not isinstance(self.pricing_source, str) or not self.pricing_source:
            raise PricingNotConfirmedError(
                "ConfirmedPricing requires a non-empty pricing_source naming "
                "the provider's published price sheet; a price without a "
                "source is an invented number")
        if (self.usd_per_1m_prompt_tokens < 0
                or self.usd_per_1m_completion_tokens < 0):
            raise PricingNotConfirmedError("negative prices are invalid")

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.usd_per_1m_prompt_tokens
                + completion_tokens * self.usd_per_1m_completion_tokens) / 1e6


@dataclass(frozen=True)
class UsageLedgerEntry:
    """One recorded request. ``estimated_cost_usd`` is None unless pricing
    was confirmed for the profile."""

    profile_id: str
    request_id: str
    model_snapshot: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float | None


@dataclass
class _ProfileBook:
    hard_budget_requests: int | None
    hard_budget_usd: float | None
    pricing: ConfirmedPricing | None
    request_count: int = 0
    prompt_tokens_total: int = 0
    completion_tokens_total: int = 0
    estimated_cost_usd_total: float = 0.0
    entries: list[UsageLedgerEntry] = field(default_factory=list)


class UsageLedger:
    """Append-only per-profile usage accounting with hard budgets."""

    def __init__(self) -> None:
        self._books: dict[str, _ProfileBook] = {}

    # ---- registration ---------------------------------------------------
    def register_profile(self, profile_id: str, *,
                         hard_budget_requests: int | None = None,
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
        if hard_budget_requests is not None and hard_budget_requests < 0:
            raise ValueError("hard_budget_requests must be >= 0")
        if hard_budget_usd is not None and hard_budget_usd < 0:
            raise ValueError("hard_budget_usd must be >= 0")
        self._books[profile_id] = _ProfileBook(
            hard_budget_requests=hard_budget_requests,
            hard_budget_usd=hard_budget_usd,
            pricing=pricing)

    # ---- recording ------------------------------------------------------
    def record(self, profile_id: str, *, request_id: str, model_snapshot: str,
               prompt_tokens: int, completion_tokens: int) -> UsageLedgerEntry:
        """Record one request's usage. Raises :class:`UsageBudgetBlocked`
        (and records NOTHING) when a hard budget would be exceeded."""
        if profile_id not in self._books:
            raise ValueError(
                f"profile {profile_id!r} is not registered in this ledger; "
                "refusing to count usage against an undeclared budget")
        book = self._books[profile_id]
        prompt_tokens = int(prompt_tokens)
        completion_tokens = int(completion_tokens)
        if prompt_tokens < 0 or completion_tokens < 0:
            raise ValueError("token counts must be >= 0")

        if (book.hard_budget_requests is not None
                and book.request_count + 1 > book.hard_budget_requests):
            raise UsageBudgetBlocked({
                "status": "BLOCKED",
                "error_category": "budget_exhausted",
                "profile_id": profile_id,
                "reason": (
                    f"recording request {book.request_count + 1} would "
                    f"exceed hard_budget_requests="
                    f"{book.hard_budget_requests}"),
                "request_count": book.request_count,
                "hard_budget_requests": book.hard_budget_requests,
                "recorded": False,
            })
        cost: float | None = None
        if book.pricing is not None:
            cost = book.pricing.cost_usd(prompt_tokens, completion_tokens)
            if (book.hard_budget_usd is not None
                    and book.estimated_cost_usd_total + cost
                    > book.hard_budget_usd):
                raise UsageBudgetBlocked({
                    "status": "BLOCKED",
                    "error_category": "budget_exhausted",
                    "profile_id": profile_id,
                    "reason": (
                        f"estimated cost {book.estimated_cost_usd_total + cost:.6f}"
                        f" USD would exceed hard_budget_usd="
                        f"{book.hard_budget_usd}"),
                    "estimated_cost_usd_total": book.estimated_cost_usd_total,
                    "hard_budget_usd": book.hard_budget_usd,
                    "recorded": False,
                })

        entry = UsageLedgerEntry(
            profile_id=profile_id,
            request_id=request_id,
            model_snapshot=model_snapshot,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            estimated_cost_usd=cost)
        book.entries.append(entry)
        book.request_count += 1
        book.prompt_tokens_total += prompt_tokens
        book.completion_tokens_total += completion_tokens
        if cost is not None:
            book.estimated_cost_usd_total += cost
        return entry

    def record_response(self, profile_id: str,
                        response: GenerationResponse) -> UsageLedgerEntry:
        """Convenience: record a GenerationResponse's provider-reported usage
        (absent usage counts as zero tokens but still one request)."""
        return self.record(
            profile_id,
            request_id=response.request_id,
            model_snapshot=response.model_snapshot,
            prompt_tokens=response.prompt_tokens or 0,
            completion_tokens=response.completion_tokens or 0)

    # ---- inspection -----------------------------------------------------
    def summary(self, profile_id: str) -> dict[str, Any]:
        if profile_id not in self._books:
            raise ValueError(f"profile {profile_id!r} is not registered")
        book = self._books[profile_id]
        return {
            "profile_id": profile_id,
            "request_count": book.request_count,
            "prompt_tokens_total": book.prompt_tokens_total,
            "completion_tokens_total": book.completion_tokens_total,
            "estimated_cost_usd_total": (
                book.estimated_cost_usd_total if book.pricing is not None
                else None),
            "hard_budget_requests": book.hard_budget_requests,
            "hard_budget_usd": book.hard_budget_usd,
            "pricing_confirmed": book.pricing is not None,
            "pricing_source": (book.pricing.pricing_source
                               if book.pricing is not None else None),
        }

    def entries(self, profile_id: str) -> tuple[UsageLedgerEntry, ...]:
        if profile_id not in self._books:
            raise ValueError(f"profile {profile_id!r} is not registered")
        return tuple(self._books[profile_id].entries)
