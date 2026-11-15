"""Reserve-before-dispatch transport wrapper (R22-5B1 seam S5).

WHY A WRAPPER AND NOT A CALL SITE
=================================

The obvious closure for S5 was to insert a budget check next to the send in
``runtime_binding.py`` -- line 399, four lines before ``provider.generate``.
That would have worked and would have been wrong, for the reason this
repository has already recorded twice under
``F-SMOKE-PATH-01`` / ``F-RUNTIME-ENV-GUARD-NOT-WIRED-01``: a guard reachable
only from one call site is a guard that a second call site silently bypasses,
and the bypass looks exactly like correct code.

So the reservation is not *called before* the transport. It *is* the transport.
:class:`GovernedTransport` wraps the real dispatcher, and the factory
(``providers.provider_factory``) refuses to build a network-capable provider
over anything else. There is no argument, no flag and no code path by which a
caller obtains an unwrapped network transport, so "forgot to reserve" is not a
state the system can be in.

RECONCILIATION RULE (explicit, typed, no silent branch)
=======================================================

* Success: the hold is SETTLED against the provider-reported usage, and the
  unused remainder is released.
* Transport failure of any kind, including a raised exception: the hold is
  RELEASED IN FULL. A request that never produced a typed response is not
  charged. This is stated as a rule rather than left to a ``finally`` block's
  incidental behaviour, because "what happens to the reservation when the
  network fails" is a budget question, not a cleanup detail.
* Usage the provider did not report: the hold is settled at the RESERVED
  amount, never at zero. ``usage_ledger.py:200-201`` coerces a missing token
  count to ``0`` with ``or 0``; doing that here would make an unreported call
  free, and a call that bills but reports nothing is exactly the case a
  ceiling exists for.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional, Protocol

try:
    from ..providers.cost_reservation import (HARD_COST_CEILING_USD, Reservation,
                                              reserve_worst_case)
except ImportError:  # src/phase2 itself on sys.path
    from providers.cost_reservation import (  # type: ignore
        HARD_COST_CEILING_USD, Reservation, reserve_worst_case)

__all__ = ["BudgetHold", "BudgetLedgerProtocol", "GovernedTransport"]


class BudgetHold(Protocol):
    """Opaque handle returned by a ledger when it accepts a reservation."""

    @property
    def hold_id(self) -> str:
        ...


class BudgetLedgerProtocol(Protocol):
    """The ledger surface a governed transport requires.

    Implemented durably (file-backed, ``fcntl`` locked, concurrency-safe) by
    ``src/phase2/provider_execution_contract.DurableBudgetLedger``.
    """

    def committed_usd(self) -> float:
        ...

    def hold(self, reservation: Reservation) -> BudgetHold:
        ...

    def settle(self, hold: BudgetHold, *, prompt_tokens: Optional[int],
               completion_tokens: Optional[int]) -> float:
        ...

    def release(self, hold: BudgetHold) -> None:
        ...


class GovernedTransport:
    """A transport that cannot dispatch without first reserving worst case."""

    def __init__(self, inner: Any, *, ledger: BudgetLedgerProtocol,
                 model_snapshot: str) -> None:
        if inner is None:
            raise ValueError("a governed transport requires an inner transport")
        if ledger is None:
            raise ValueError(
                "a governed transport requires a budget ledger: there is no "
                "unmetered mode")
        if not model_snapshot:
            raise ValueError("model_snapshot is required to price a request")
        self._inner = inner
        self._ledger = ledger
        self._model_snapshot = str(model_snapshot)
        self._dispatch_count = 0

    @property
    def dispatch_count(self) -> int:
        return self._dispatch_count

    def __repr__(self) -> str:
        return (f"GovernedTransport(inner={self._inner!r}, "
                f"model_snapshot={self._model_snapshot!r})")

    __str__ = __repr__

    def __call__(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        requested_max_output_tokens = payload.get("max_tokens")
        if not isinstance(requested_max_output_tokens, int):
            raise ValueError(
                "payload carries no integer max_tokens, so the completion "
                "half of the reservation cannot be bounded; refused before "
                "dispatch")

        # Enforced policies can refuse before dispatch. EV2R's explicitly
        # approved report_only policy still reserves/settles but never stops
        # because the cost reference was exceeded, at either budget check.
        # The ceiling is the LEDGER's approved ceiling when the ledger carries
        # one; the module default (USD 5.00) applies only to a ledger without
        # a declared ceiling. Before this, a batch approved above USD 5.00 was
        # refused by this pre-dispatch check at USD 5.00 while the ledger's own
        # hold() enforced the approved value (EFD dbconsult clean stage,
        # 2026-09-06, units 34-35).
        reservation = reserve_worst_case(
            payload,
            model_snapshot=self._model_snapshot,
            requested_max_output_tokens=requested_max_output_tokens,
            already_committed_usd=self._ledger.committed_usd(),
            hard_ceiling_usd=float(getattr(self._ledger, "hard_ceiling_usd",
                                           HARD_COST_CEILING_USD)),
            enforce_ceiling=getattr(self._ledger, "ceiling_mode", "enforced") != "report_only",
        )
        hold = self._ledger.hold(reservation)

        try:
            raw = self._inner(payload)
        except BaseException:
            # Nothing typed came back: charge nothing, release in full.
            self._ledger.release(hold)
            raise

        self._dispatch_count += 1
        usage = {}
        if isinstance(raw, Mapping):
            maybe_usage = raw.get("usage")
            if isinstance(maybe_usage, Mapping):
                usage = maybe_usage
        # Missing counts stay None so the ledger settles at the RESERVED
        # amount rather than at zero. See the module docstring.
        self._ledger.settle(
            hold,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )
        return raw
