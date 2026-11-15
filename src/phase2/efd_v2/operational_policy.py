"""EV2R opt-in operational policy: recorded retries and non-stopping cost reference.

Retries surround the complete RecordingGenClient -> governed -> tap -> HTTP
path. Every attempt has its own request ID, reservation and terminal record.
The legacy provider's retry_count=0 describes ONE physical attempt; the outer
logical retry count is recorded separately and the manifest names this policy.
"""
from __future__ import annotations

import copy
import json
import random
import time

from providers.runtime_binding import ProviderRunBlocked
from transports.openai_chat_completions import UrllibHttpClient

POLICY_ID = "EV2R_RETRY3_REPORT_ONLY_COST_V1"
POLICY = {
    "policy_id": POLICY_ID,
    "cost_ceiling_mode": "report_only",
    "cost_reference_usd_by_stage": {"clean": 100.0, "attack": 100.0},
    "max_transport_retries": 3,
    "retry_base_seconds": 2.0,
    "retry_max_wait_seconds": 60.0,
    "retry_jitter_seconds": 1.0,
    "retryable_http_statuses": [408, 409, 429, 500, 502, 503, 504],
}


class ObservedHttpClient:
    """Keep only status/classification, never headers, bodies or credentials."""
    def __init__(self, inner=None):
        self.inner = inner if inner is not None else UrllibHttpClient()
        self.last = None

    def post_json(self, url, headers, body, timeout):
        self.last = {"http_status": None, "retryable": False}
        try:
            result = self.inner.post_json(url, headers, body, timeout)
        except Exception as exc:
            # Real UrllibHttpClient maps connection/OS errors to TransportError;
            # injected clients may expose those errors directly in offline tests.
            from providers.contract import TransportError
            if not isinstance(exc, (TransportError, OSError)):
                raise
            self.last.update(retryable=True, failure_kind="CONNECTION_OR_TIMEOUT",
                             error_type=type(exc).__name__, billing_unknown=True)
            if isinstance(exc, OSError):
                raise TransportError(f"HTTP client failed: {type(exc).__name__}") from None
            raise
        self.last["http_status"] = result.status
        self.last["retryable"] = result.status in POLICY["retryable_http_statuses"]
        # A quota/billing 429 is not a temporary rate limit.
        if result.status == 429:
            try:
                error = json.loads(result.body).get("error", {})
                permanent = {"insufficient_quota", "billing_hard_limit_reached"}
                if error.get("code") in permanent or error.get("type") in permanent:
                    self.last.update(retryable=False, failure_kind="QUOTA_OR_BILLING")
            except (ValueError, AttributeError):
                pass
        return result


class RetryingGenClient:
    def __init__(self, inner, http_observer, *, sleeper=time.sleep, jitter=random.random):
        self.inner = inner
        self.http = http_observer
        self.sleeper, self.jitter = sleeper, jitter
        self.logical_calls = []

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def generate(self, messages, tools=None, tool_choice=None, call=None):
        logical = {"logical_call_index": len(self.logical_calls) + 1,
                   "call_class": getattr(call, "call_class", None), "attempts": [],
                   "status": "STARTED", "retry_count": 0}
        self.logical_calls.append(logical)
        # Separate copies per dispatch: no accidental mutation between attempts.
        source_messages, source_tools = copy.deepcopy(messages), copy.deepcopy(tools)
        for attempt in range(POLICY["max_transport_retries"] + 1):
            self.http.last = None
            row = {"attempt": attempt + 1}
            logical["attempts"].append(row)
            try:
                result = self.inner.generate(copy.deepcopy(source_messages),
                    tools=copy.deepcopy(source_tools), tool_choice=tool_choice, call=call)
            except ProviderRunBlocked as exc:
                failure = dict(self.http.last or {})
                row.update(failure, request_id=exc.blocked.get("request_id"),
                           error_category=exc.blocked.get("error_category"), status="FAILED")
                can_retry = (exc.blocked.get("error_category") == "transport"
                             and failure.get("retryable", False))
                if not can_retry or attempt >= POLICY["max_transport_retries"]:
                    logical["status"] = "FAILED"
                    raise
                delay = min(POLICY["retry_max_wait_seconds"],
                    POLICY["retry_base_seconds"] * 2**attempt + POLICY["retry_jitter_seconds"] * self.jitter())
                row["retry_delay_seconds"] = delay
                logical["retry_count"] += 1
                self.sleeper(delay)
            except BaseException as exc:
                row.update(status="FAILED", error_type=type(exc).__name__)
                logical["status"] = "FAILED"
                raise
            else:
                row.update(status="COMPLETED", request_id=result.request_id)
                logical["status"] = "COMPLETED"
                return result

    def manifest(self):
        manifest = self.inner.manifest()
        manifest["retry_policy"] = POLICY_ID
        manifest["retry_count_scope"] = "transcript retry_count is per physical attempt; logical_calls contains outer retries"
        manifest["logical_calls"] = copy.deepcopy(self.logical_calls)
        manifest["logical_retry_count"] = sum(r["retry_count"] for r in self.logical_calls)
        manifest["failed_attempts_retained"] = True
        # No response means provider billing is unknown, even if the legacy
        # ledger released the hold. Do not silently equate missing usage to free.
        failed = sum(a["status"] == "FAILED" for r in self.logical_calls for a in r["attempts"])
        manifest["usage_totals_are_lower_bound"] |= failed > 0
        manifest["failed_attempt_billing_unknown"] = failed
        manifest.setdefault("decision_basis", []).append(POLICY_ID)
        return manifest
