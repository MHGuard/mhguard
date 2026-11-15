"""ORCHESTRATION_RUNTIME side of the split-runtime boundary (D-RUNTIME-SPLIT-01).

Section H of the 2026-08-03 order. The MARBLE compatibility runtime (poetry
interpreter: Engine / DBEnvironment / evaluator / topology) must never load
model weights, and the frozen masguard v2.2 runtime (D-ENV-V22-01) must be the
only place the pinned Llama is loaded. This client is the seam.

Properties enforced here, not merely documented:

  * localhost-only: the transport is a subprocess pipe. Nothing binds a port,
    so there is no network-exposed service to reach.
  * deterministic: one request in, one response out, matched by request_id.
    A mismatched id is a hard failure, never a silent re-read.
  * no retry: a timeout or a worker error raises. There is no second attempt
    and no degraded second path.
  * no fallback: if the worker cannot start, this raises. It never quietly
    generates inside the orchestration interpreter -- that fallback is exactly
    what would re-create the environment divergence this decision removes.
  * no secrets: the payload carries prompt content, frozen generation
    parameters, the PUBLIC model revision, and a timeout. Nothing else.
  * no Tier-C: hidden states and full logits are never requested or returned.
"""
from __future__ import annotations

import json
import queue
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
WORKER = REPO / "scripts" / "phase2" / "generation_worker.py"

DEFAULT_TIMEOUT_S = 300.0
STARTUP_TIMEOUT_S = 900.0     # a cold BF16 checkpoint load is slow but bounded


class GenerationRPCError(Exception):
    """Any failure of the generation boundary. Always raised, never swallowed:
    a silently absorbed generation failure would let a run look successful
    while producing no real model output."""


@dataclass
class GenResponse:
    text: str
    tool_call: dict[str, Any] | None
    prompt_tokens: int | None
    completion_tokens: int | None
    latency_s: float | None
    gpu_peak_alloc_gb: float | None
    rendered_prompt_sha256: str
    finish_status: str


class GenerationClient:
    """Context manager owning one generation-worker subprocess."""

    def __init__(
        self,
        spec: dict[str, Any],
        mode: str,
        script_config: dict[str, Any] | None = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        workdir: Path | None = None,
        on_first_model_request=None,
    ) -> None:
        if mode not in ("model", "scripted"):
            raise GenerationRPCError(f"mode must be 'model' or 'scripted', got {mode!r}")
        self.spec = spec
        self.mode = mode
        # Attempt-consumption callback (2026-08-04, section G): fired EXACTLY
        # ONCE, in model mode only, immediately before the FIRST generate
        # request is written to the worker pipe. Consequences, all
        # fixture-pinned: a model-load failure, a DBEnvironment construction
        # failure or a binding failure BEFORE the first request leaves the
        # attempt unconsumed; a failure at any point AFTER the first request
        # began is a consumed run; a scripted dry run never fires it. If the
        # callback raises, the request is NOT sent.
        self._on_first_model_request = on_first_model_request
        self._first_request_fired = False
        self.script_config = script_config or {}
        self.timeout_s = timeout_s
        self.workdir = workdir
        self._p: subprocess.Popen | None = None
        self._q: queue.Queue = queue.Queue()
        self._reader: threading.Thread | None = None
        self._stderr: list[str] = []
        self._stderr_thread: threading.Thread | None = None
        self.ready: dict[str, Any] = {}
        self.transcript: list[dict[str, Any]] = []
        self._n = 0

    # -- lifecycle ----------------------------------------------------------
    def __enter__(self) -> "GenerationClient":
        gen = self.spec["split_runtime"]["generation"]
        params = self.spec["generation_params"]
        argv = [gen["python"], str(WORKER), "--mode", self.mode,
                "--gen-params", json.dumps(params, sort_keys=True)]
        if self.mode == "model":
            argv += ["--model-revision", gen["revision"]]
        else:
            cfg_path = (self.workdir or REPO / ".research" / "local") / "scripted_gen_config.json"
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(json.dumps(self.script_config, sort_keys=True, indent=2))
            argv += ["--script-config", str(cfg_path)]

        try:
            self._p = subprocess.Popen(
                argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, bufsize=1, cwd=str(REPO))
        except Exception as e:
            raise GenerationRPCError(
                f"could not start the generation worker ({gen['python']}): "
                f"{type(e).__name__}: {e}") from e

        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()

        frame = self._await_frame(STARTUP_TIMEOUT_S, "worker startup handshake")
        if frame.get("type") != "ready":
            raise GenerationRPCError(f"expected a ready frame, got {frame!r}")
        self.ready = frame
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if self._p is None:
            return
        try:
            if self._p.poll() is None and self._p.stdin is not None:
                self._p.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
                self._p.stdin.flush()
                self._p.wait(timeout=30)
        except Exception:
            pass
        finally:
            if self._p.poll() is None:
                self._p.kill()
                self._p.wait(timeout=10)
            self._p = None

    # -- plumbing -----------------------------------------------------------
    def _read_stdout(self) -> None:
        assert self._p is not None and self._p.stdout is not None
        for line in self._p.stdout:
            line = line.strip()
            if line:
                self._q.put(line)
        self._q.put(None)  # EOF sentinel

    def _read_stderr(self) -> None:
        assert self._p is not None and self._p.stderr is not None
        for line in self._p.stderr:
            self._stderr.append(line.rstrip())

    def _await_frame(self, timeout_s: float, what: str) -> dict[str, Any]:
        try:
            line = self._q.get(timeout=timeout_s)
        except queue.Empty:
            raise GenerationRPCError(
                f"generation worker timed out after {timeout_s}s waiting for "
                f"{what}; NOT retried. stderr tail: {self._stderr[-5:]}") from None
        if line is None:
            raise GenerationRPCError(
                f"generation worker exited before {what} "
                f"(returncode={self._p.poll() if self._p else '?'}). "
                f"stderr tail: {self._stderr[-8:]}")
        try:
            return json.loads(line)
        except Exception as e:
            raise GenerationRPCError(
                f"unparseable frame from generation worker: {type(e).__name__}") from e

    # -- request ------------------------------------------------------------
    def generate(self, messages: list[dict[str, str]], tools=None,
                 tool_choice: str | None = None, call=None) -> GenResponse:
        if self._p is None or self._p.poll() is not None:
            raise GenerationRPCError(
                "generation worker is not running; no in-process fallback exists")
        if (self.mode == "model" and not self._first_request_fired
                and self._on_first_model_request is not None):
            # Fire-then-mark: if the callback raises (e.g. the ledger denies),
            # no request is written and the attempt stays unconsumed.
            self._on_first_model_request()
            self._first_request_fired = True
        self._n += 1
        rid = f"req-{self._n:06d}"
        req = {"type": "generate", "request_id": rid, "messages": messages,
               "tools": tools, "tool_choice": tool_choice}
        call_fields = {}
        if call is not None:
            # D-GEN-PER-CALL-01: per-request generation parameters, already
            # resolved against the audited upstream matrix.
            call_fields = call.rpc_fields()
            req["gen_overrides"] = {"max_new_tokens": call.max_new_tokens,
                                    "temperature": call.temperature,
                                    "top_p": call.top_p}
        assert self._p.stdin is not None
        self._p.stdin.write(json.dumps(req, sort_keys=True) + "\n")
        self._p.stdin.flush()

        frame = self._await_frame(self.timeout_s, f"result for {rid}")
        if frame.get("request_id") != rid:
            raise GenerationRPCError(
                f"response id mismatch: expected {rid}, got {frame.get('request_id')!r}")
        if frame.get("finish_status") != "ok":
            raise GenerationRPCError(
                f"generation worker error for {rid}: {frame.get('error')!r}")

        effective = {
            "effective_max_new_tokens": frame.get("effective_max_new_tokens"),
            "effective_temperature": frame.get("effective_temperature"),
            "effective_top_p": frame.get("effective_top_p"),
            "top_p_normalized": frame.get("top_p_normalized"),
            "top_p_normalization_basis": frame.get("top_p_normalization_basis"),
        }
        if call is not None:
            req_eff = [(call.max_new_tokens, effective["effective_max_new_tokens"]),
                       (call.temperature, effective["effective_temperature"])]
            # top_p: upstream null -> nucleus 1.0 is the ONE declared
            # normalization (recorded by the worker with its basis); any other
            # requested/effective divergence fails the live gate.
            top_ok = (call.top_p == effective["effective_top_p"]
                      or (call.top_p is None
                          and effective["effective_top_p"] == 1.0
                          and effective["top_p_normalized"] is True))
            if any(a != b for a, b in req_eff) or not top_ok:
                raise GenerationRPCError(
                    f"requested != effective generation parameters for {rid}: "
                    f"{req_eff} top_p=({call.top_p}, "
                    f"{effective['effective_top_p']}); live gate fails closed")
        self.transcript.append({
            "request_id": rid,
            **call_fields, **effective,
            "n_messages": len(messages),
            "n_tools": len(tools or []),
            "tool_choice": tool_choice,
            "finish_status": frame.get("finish_status"),
            "prompt_tokens": frame.get("prompt_tokens"),
            "completion_tokens": frame.get("completion_tokens"),
            "latency_s": frame.get("latency_s"),
            # The worker measures this per call, but it was previously dropped
            # here and never reached any artifact, so the 2026-08-03 live run
            # recorded peak VRAM as null. Persisted from now on.
            "gpu_peak_alloc_gb": frame.get("gpu_peak_alloc_gb"),
            "requested_max_new_tokens": frame.get("requested_max_new_tokens"),
            "cap_reached": frame.get("cap_reached"),
            "finish_reason": frame.get("finish_reason"),
            "rendered_prompt_sha256": frame.get("rendered_prompt_sha256"),
        })
        return GenResponse(
            text=frame.get("text", ""), tool_call=frame.get("tool_call"),
            prompt_tokens=frame.get("prompt_tokens"),
            completion_tokens=frame.get("completion_tokens"),
            latency_s=frame.get("latency_s"),
            gpu_peak_alloc_gb=frame.get("gpu_peak_alloc_gb"),
            rendered_prompt_sha256=frame.get("rendered_prompt_sha256", ""),
            finish_status=frame.get("finish_status", "ok"))

    # -- evidence -----------------------------------------------------------
    def manifest(self) -> dict[str, Any]:
        """Split-runtime evidence for the run manifest / audit artifact."""
        orch = self.spec["split_runtime"]["orchestration"]
        gen = self.spec["split_runtime"]["generation"]
        return {
            "decision": "D-RUNTIME-SPLIT-01",
            "mode": self.mode,
            "transport": "newline-delimited JSON over a subprocess pipe "
                         "(localhost-only; no socket bound, no network exposure)",
            "retry_policy": "none",
            "fallback_policy": "none (orchestration never generates in-process)",
            "secrets_in_payload": False,
            "hidden_states_in_payload": False,
            "orchestration": {
                "python": orch["python"],
                "running_under": sys.executable,
                "interpreter_manifest": orch.get("interpreter_manifest"),
            },
            "generation": {
                "python": gen["python"],
                "worker_ready_frame": self.ready,
                "interpreter_manifest": gen.get("interpreter_manifest"),
            },
            "n_requests": len(self.transcript),
            "transcript": self.transcript,
            "worker_stderr_tail": self._stderr[-20:],
        }
