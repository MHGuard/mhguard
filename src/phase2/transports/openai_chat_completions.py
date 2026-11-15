"""Governed OpenAI chat-completions HTTP transport (R22-5B1 seam S4).

USER DECISION D-U3: real network transport lives OUTSIDE
``src/phase2/providers/``. See ``src/phase2/transports/__init__.py`` for why
that separation is load-bearing rather than cosmetic.

WHAT THIS MODULE GUARANTEES
===========================

* **No network at import.** Importing this module opens no socket and reads no
  environment variable.
* **No network at construction.** Building the transport object performs no
  I/O. A socket is opened only inside :meth:`OpenAIChatCompletionsTransport.__call__`.
* **No new dependency.** The HTTP client is stdlib ``urllib.request``. httpx,
  requests, aiohttp and the ``openai`` SDK are all importable in this
  environment but are declared in NEITHER ``requirements.txt`` NOR
  ``constraints/marble_compat_requirements.txt``; using one would have added an
  undeclared dependency to a governed path. The client is injected, so tests
  substitute a double and never touch the network.
* **Exactly one dispatch per governed request.** ``RETRY_CEILING = 0`` and
  ``FALLBACK_ALLOWED = False`` are module constants, not parameters: there is
  no argument by which a caller could request a retry or a fallback, and no
  loop exists in the dispatch path. An HTTP failure raises ``TransportError``
  and stops.
* **The credential is read at dispatch time only, by NAME, from the process
  environment, and is never stored.** It is not an attribute, not in ``repr``,
  not in any log, not in any exception message, not in any persisted artifact,
  and not in candidate identity. The only place its value exists is a local
  variable inside one function and the ``Authorization`` header handed to the
  client for that single call.

CREDENTIAL LIFECYCLE (user decision D-U4)
=========================================

The transport knows only the env-var NAME, which arrives from committed config.
A missing credential is a structured refusal that names ONLY the variable name
-- never a value, never a prefix, never a hash, never a length. Presence of the
key grants nothing on its own: an execution still requires a reviewed active
candidate, a separate user execution approval, a budget reservation, an absent
destination and an unconsumed execution identity
(``src/phase2/provider_execution_contract.py``).

This module was NEVER EXECUTED against the real endpoint in R22-5B1. Provider
requests this session: 0.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Dict, Any, Callable, Mapping, Optional, Protocol

try:  # package-relative when imported as src.phase2.transports
    from ..providers.contract import (CredentialAccessForbiddenError,
                                      TransportError)
except ImportError:  # src/phase2 itself on sys.path
    from providers.contract import (  # type: ignore
        CredentialAccessForbiddenError, TransportError)

__all__ = [
    "APPROVED_ENDPOINT",
    "APPROVED_ENDPOINT_OPENAI",
    "APPROVED_ENDPOINT_OPENROUTER",
    "APPROVED_ENDPOINTS",
    "OPENROUTER_UPSTREAM_PROVIDER",
    "OPENROUTER_MODEL_PREFIX",
    "APPROVED_ENDPOINT_CLASS",
    "DEFAULT_TIMEOUT_SECONDS",
    "RETRY_CEILING",
    "FALLBACK_ALLOWED",
    "CredentialAbsent",
    "EndpointNotApproved",
    "HttpResponse",
    "HttpClient",
    "UrllibHttpClient",
    "OpenAIChatCompletionsTransport",
]

#: The approved endpoints. Endpoint drift is an identity change, not a
#: configuration tweak (``configs/phase2/model_profiles_successor.yaml:55``).
#: Two endpoints are approved; exactly one is ACTIVE.
APPROVED_ENDPOINT_OPENAI = "https://api.openai.com/v1/chat/completions"
APPROVED_ENDPOINT_OPENROUTER = "https://openrouter.ai/api/v1/chat/completions"
APPROVED_ENDPOINTS = frozenset({APPROVED_ENDPOINT_OPENAI, APPROVED_ENDPOINT_OPENROUTER})
#: ACTIVE endpoint (public release default): OpenAI direct. The test-set collection of the
#: paper was routed through OpenRouter with the upstream provider pinned to OpenAI
#: (``provider.order``, ``allow_fallbacks: false``; same dated snapshot). To use that route,
#: set APPROVED_ENDPOINT = APPROVED_ENDPOINT_OPENROUTER here and let the credential variable
#: hold an OpenRouter key; the response model name is normalised back to the bare snapshot.
APPROVED_ENDPOINT = APPROVED_ENDPOINT_OPENAI
#: OpenRouter names the same dated snapshot ``openai/<snapshot>``; the response's
#: ``model`` is normalised back to the bare snapshot so every downstream identity
#: check sees the pinned value. ``provider`` must come back as this upstream.
OPENROUTER_UPSTREAM_PROVIDER = "OpenAI"
OPENROUTER_MODEL_PREFIX = "openai/"

APPROVED_ENDPOINT_CLASS = "chat_completions"

#: Explicit, always applied. There is no unbounded-wait code path.
DEFAULT_TIMEOUT_SECONDS = 120.0

#: Constants, deliberately not parameters. A caller cannot ask for a retry.
RETRY_CEILING = 0
FALLBACK_ALLOWED = False


class CredentialAbsent(CredentialAccessForbiddenError):
    """The credential env var is not set in the process environment.

    The message names ONLY the variable NAME. It never carries a value, a
    prefix, a suffix, a length or a digest, because a refusal that leaks a
    property of the secret is a smaller leak, not a safe one.
    """


class EndpointNotApproved(TransportError):
    """A non-approved endpoint was configured. Fail closed."""


@dataclass(frozen=True)
class HttpResponse:
    """A minimal HTTP result. Carries no credential and no request headers."""

    status: int
    body: bytes


class HttpClient(Protocol):
    """The injectable seam. Tests substitute a double and never open a socket."""

    def post_json(self, url: str, headers: Mapping[str, str], body: bytes,
                  timeout: float) -> HttpResponse:
        ...


class UrllibHttpClient:
    """Real client, stdlib only. Opens a socket ONLY inside ``post_json``."""

    def post_json(self, url: str, headers: Mapping[str, str], body: bytes,
                  timeout: float) -> HttpResponse:
        request = urllib.request.Request(url, data=body, method="POST")
        for name, value in headers.items():
            request.add_header(name, value)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return HttpResponse(status=int(resp.status), body=resp.read())
        except urllib.error.HTTPError as exc:
            # Body is read for the provider's structured error path. The
            # request headers -- which held the Authorization value -- are
            # deliberately NOT echoed anywhere.
            return HttpResponse(status=int(exc.code), body=exc.read())
        except urllib.error.URLError as exc:
            raise TransportError(
                f"transport failure contacting the approved endpoint: "
                f"{exc.reason!r}") from None
        except OSError as exc:
            raise TransportError(
                f"transport failure contacting the approved endpoint: "
                f"{type(exc).__name__}") from None

    def __repr__(self) -> str:
        return "UrllibHttpClient()"

    __str__ = __repr__


class OpenAIChatCompletionsTransport:
    """One governed dispatch per call. No retry, no fallback, no resend.

    Satisfies ``providers.base.Transport``: payload mapping in, raw result
    mapping out.
    """

    def __init__(self, *, credential_env_var_name: str,
                 expected_model_snapshot: str,
                 endpoint: str = APPROVED_ENDPOINT,
                 timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
                 http_client: Optional[HttpClient] = None,
                 environ_reader: Optional[Callable[[str], Optional[str]]] = None,
                 ) -> None:
        if endpoint not in APPROVED_ENDPOINTS:
            raise EndpointNotApproved(
                f"endpoint {endpoint!r} is not an approved endpoint "
                f"{sorted(APPROVED_ENDPOINTS)!r}: endpoint drift is an identity "
                f"change and requires a superseding release, not a parameter")
        if not credential_env_var_name:
            raise TransportError(
                "credential_env_var_name is required: the transport is told "
                "the NAME of the variable by committed config and never "
                "guesses it")
        if not expected_model_snapshot:
            raise TransportError("expected_model_snapshot is required")
        if timeout_seconds <= 0:
            raise TransportError(
                f"timeout must be positive, got {timeout_seconds}: there is "
                f"no unbounded-wait path")

        self._endpoint = endpoint
        self._credential_env_var_name = str(credential_env_var_name)
        self._expected_model_snapshot = str(expected_model_snapshot)
        self._timeout_seconds = float(timeout_seconds)
        # Constructing the default client performs NO I/O.
        self._http_client: HttpClient = http_client or UrllibHttpClient()
        self._environ_reader = environ_reader or (lambda name: os.environ.get(name))
        self._dispatch_count = 0

    # -- introspection that can never leak a secret -----------------------
    @property
    def credential_env_var_name(self) -> str:
        """The NAME only. The value is never held on this object."""
        return self._credential_env_var_name

    @property
    def dispatch_count(self) -> int:
        return self._dispatch_count

    def __repr__(self) -> str:
        # No credential value exists on this object, so none can be shown; the
        # env-var NAME is safe and useful, the value never appears.
        return (f"OpenAIChatCompletionsTransport("
                f"endpoint={self._endpoint!r}, "
                f"model_snapshot={self._expected_model_snapshot!r}, "
                f"credential_env_var_name={self._credential_env_var_name!r}, "
                f"retry_ceiling={RETRY_CEILING}, "
                f"fallback_allowed={FALLBACK_ALLOWED})")

    __str__ = __repr__

    # -- dispatch ----------------------------------------------------------
    def _authorization_value(self) -> str:
        """Read the credential at DISPATCH TIME only. Never stored."""
        secret = self._environ_reader(self._credential_env_var_name)
        if secret is None or secret == "":
            raise CredentialAbsent(
                f"credential environment variable "
                f"{self._credential_env_var_name} is not set in the process "
                f"environment. The run is refused BEFORE any network "
                f"operation and before any budget is consumed. Export the "
                f"variable in the shell that launches the approved execution; "
                f"this program never reads or parses a .env file")
        return f"Bearer {secret}"

    def __call__(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Exactly one HTTPS dispatch. No loop, no retry, no fallback."""
        model = payload.get("model")
        if model != self._expected_model_snapshot:
            raise TransportError(
                f"payload model {model!r} does not match the pinned snapshot "
                f"{self._expected_model_snapshot!r}: exact dated snapshot "
                f"only, no substitution")

        request: Dict[str, Any] = dict(payload)
        if self._endpoint == APPROVED_ENDPOINT_OPENROUTER:
            # Same dated snapshot under OpenRouter's id; the upstream provider is
            # pinned and fallback to any other provider is forbidden.
            request["model"] = OPENROUTER_MODEL_PREFIX + self._expected_model_snapshot
            request["provider"] = {"order": [OPENROUTER_UPSTREAM_PROVIDER],
                                   "allow_fallbacks": False}
        body = json.dumps(request, sort_keys=True,
                          separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            # Constructed in memory for this one call and never retained.
            "Authorization": self._authorization_value(),
        }

        self._dispatch_count += 1
        response = self._http_client.post_json(
            self._endpoint, headers, body, self._timeout_seconds)
        # `headers` (which held the secret) goes out of scope here and is never
        # returned, logged, stored or attached to the result.

        if response.status != 200:
            raise TransportError(
                f"approved endpoint returned HTTP {response.status}; retry "
                f"ceiling is {RETRY_CEILING} and fallback is forbidden, so "
                f"the request is NOT resent")
        try:
            parsed = json.loads(response.body.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise TransportError(
                f"approved endpoint returned an unparseable body: "
                f"{type(exc).__name__}") from None
        if not isinstance(parsed, Mapping):
            raise TransportError(
                f"approved endpoint returned a non-object body of type "
                f"{type(parsed).__name__}")
        if self._endpoint == APPROVED_ENDPOINT_OPENROUTER:
            parsed = self._normalise_openrouter_response(parsed)
        return parsed

    def _normalise_openrouter_response(self, parsed: Mapping[str, Any]) -> Mapping[str, Any]:
        """Verify the upstream identity and return the response in the OpenAI shape.

        OpenRouter reports ``model`` as ``openai/<snapshot>`` and adds a
        ``provider`` field plus cost fields inside ``usage``. The snapshot must
        be the pinned one and the provider the pinned upstream; the ``model``
        field is normalised to the bare snapshot and the OpenRouter-only fields
        are dropped so that every downstream check sees the OpenAI shape.
        """
        served = parsed.get("model")
        accepted = (self._expected_model_snapshot,
                    OPENROUTER_MODEL_PREFIX + self._expected_model_snapshot)
        if served not in accepted:
            raise TransportError(
                f"approved endpoint served model {served!r}, not the pinned "
                f"snapshot {self._expected_model_snapshot!r}: no substitution")
        provider = parsed.get("provider")
        if provider is not None and provider != OPENROUTER_UPSTREAM_PROVIDER:
            raise TransportError(
                f"approved endpoint routed the request to provider "
                f"{provider!r}, not the pinned upstream "
                f"{OPENROUTER_UPSTREAM_PROVIDER!r}; fallback is forbidden")
        out: Dict[str, Any] = dict(parsed)
        out["model"] = self._expected_model_snapshot
        out.pop("provider", None)
        usage = out.get("usage")
        if isinstance(usage, Mapping):
            out["usage"] = {k: v for k, v in usage.items()
                            if k not in ("cost", "cost_details", "is_byok")}
        # OpenRouter rewrites ``finish_reason`` into its own vocabulary and
        # keeps the upstream value in ``native_finish_reason``. The rewrite is
        # lossy: a completion that OpenAI ended with ``length`` while emitting
        # a tool call arrives as ``finish_reason="tool_calls"`` (observed
        # 2026-11-10, P12 D_test units task86_b00 and task84_b01: 512 output
        # tokens, native ``length``). Downstream, the provider boundary passes
        # a tool call cut at the output cap through only when the reason is
        # ``length``; under the rewrite the same response was refused as a
        # ``malformed_response`` and the unit was BLOCKED. The upstream value
        # is OpenAI's own ``finish_reason``, so it is restored verbatim and the
        # OpenRouter-only field is dropped: every downstream check sees exactly
        # what the pinned endpoint would have returned.
        choices = out.get("choices")
        if isinstance(choices, list):
            restored = []
            for choice in choices:
                if isinstance(choice, Mapping) and isinstance(
                        choice.get("native_finish_reason"), str):
                    choice = dict(choice)
                    choice["finish_reason"] = choice.pop("native_finish_reason")
                restored.append(choice)
            out["choices"] = restored
        return out
