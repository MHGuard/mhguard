"""During-incident evidence (EVIDENCE_V2_ABC, parts A and B3).

A. ``IncidentPoller`` samples every SQL-backed projection of every channel
   while the anomaly workload runs. It is started by the runtime clone's
   generic ``MARBLE_DURING_WORKLOAD_HOOK`` (patch A1 in ``db_env.py``) right
   before the trigger subprocess starts and stopped right after it exits.
   The first sample is taken synchronously BEFORE the trigger starts, so it
   is the pre-incident baseline. The hook receives NO task id, NO anomaly
   family, NO label and NO evaluator state.

   The poller connects the way ``dbenv_lifecycle.Monitor`` does: with the
   workload credentials exported to the process by ``apply_spec_env``
   (the observer role does not exist yet during construction), in a
   read-only session with ``pg_stat_statements.track = 'none'`` so its own
   statements never enter the statement history the actors read.

B3. ``render_history`` reads the run's own Prometheus (``MARBLE_DBENV_PROM_URL``)
   for ``pg_locks_count`` / ``pg_stat_activity_count`` over the container's
   lifetime and reports baseline / peak / last with elapsed seconds relative
   to the trigger start recorded by the poller.

``IncidentAwareBackend`` wraps the identity-recording observer backend: the
incident and history tools are rendered from the store (then scrubbed by the
mandatory ``evidence_channels.scrub``); every other tool is delegated
unchanged, so the live projections keep their v1 behaviour.
"""
from __future__ import annotations

import json
import os
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

import evidence_channels as EC
import evidence_channels_v2 as V2

POLL_SECONDS = 3.0
INCIDENT_CHAR_BUDGET = 2600      # below the runtime's per-item memory clip (3000)
HISTORY_CHAR_BUDGET = 1200
HOOK_ENV = "MARBLE_DURING_WORKLOAD_HOOK"
HOOK_SPEC = "evidence_incident:during_workload_hook"


def _num(x: Any) -> Optional[float]:
    try:
        if x is None or x == "":
            return None
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_table(text: str) -> tuple[list[str], list[list[str]]]:
    lines = [ln for ln in (text or "").splitlines()]
    if not lines:
        return [], []
    cols = [c.strip() for c in lines[0].split(" | ")]
    rows = [[c for c in ln.split(" | ")] for ln in lines[1:] if ln.strip() != ""]
    return cols, rows


def _agg(cols: list[str], rows: list[list[str]], column: str, how: str,
         ident: Optional[str] = None) -> tuple[Any, Optional[str]]:
    """One metric value (and the identifier row for 'max')."""
    if how == "count_rows":
        return len(rows), None
    if column not in cols:
        return None, None
    ci = cols.index(column)
    ii = cols.index(ident) if ident and ident in cols else None
    vals = [(r[ci] if ci < len(r) else "") for r in rows]
    if how == "value":
        return (_num(vals[0]) if vals else None), None
    if how == "sum":
        return sum(v for v in (_num(x) for x in vals) if v is not None), None
    if how == "max":
        best, who = None, None
        for r in rows:
            v = _num(r[ci] if ci < len(r) else "")
            if v is not None and (best is None or v > best):
                best, who = v, (r[ii] if ii is not None and ii < len(r) else None)
        return best, who
    if how == "count_zero":
        return sum(1 for x in vals if _num(x) == 0), None
    if how == "count_nonempty":
        return sum(1 for x in vals if str(x).strip() not in ("", "None")), None
    if how.startswith("count_eq:"):
        target = how.split(":", 1)[1]
        return sum(1 for x in vals if str(x) == target), None
    if how == "text_first":
        return (vals[0] if vals else ""), None
    if how == "text_first_nonempty":
        for r in rows:
            x = r[ci] if ci < len(r) else ""
            if str(x).strip() not in ("", "None"):
                return x, (r[ii] if ii is not None and ii < len(r) else None)
        return "", None
    return None, None


class IncidentStore:
    """All polls of one construction plus the derived summaries."""

    def __init__(self) -> None:
        self.started_at: Optional[float] = None
        self.stopped_at: Optional[float] = None
        self.polls: list[dict[str, Any]] = []      # {"t": epoch, "elapsed_s": float, "texts": {tool: text}, "errors": {tool: str}}
        self.connect_errors = 0
        self.tools = V2.polled_tools()
        self.snapshot_id: Optional[str] = None
        # P4 (2026-09-11): two-anomaly tasks fire the during-workload hook once per anomaly trigger; every
        # window is recorded, elapsed_s stays relative to the FIRST window start, peaks are taken over all polls.
        self.windows: list[dict[str, Any]] = []

    # -- record ------------------------------------------------------------
    def add_poll(self, t: float, texts: Mapping[str, str], errors: Mapping[str, str]) -> None:
        elapsed = 0.0 if self.started_at is None else round(t - self.started_at, 1)
        self.polls.append({"t": t, "elapsed_s": elapsed, "texts": dict(texts), "errors": dict(errors)})

    def to_record(self) -> dict[str, Any]:
        return {"schema": "efd-evidence-v2-incident-series-v1",
                "poll_seconds": POLL_SECONDS, "started_at_utc": _iso(self.started_at),
                "stopped_at_utc": _iso(self.stopped_at), "n_polls": len(self.polls),
                "connect_errors": self.connect_errors, "snapshot_id": self.snapshot_id,
                "n_windows": len(self.windows), "windows": [dict(w, started_at_utc=_iso(w["started_at"]), stopped_at_utc=_iso(w.get("stopped_at"))) for w in self.windows],
                "tools": [t for _c, t in self.tools], "polls": self.polls}

    def write(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.to_record(), indent=1, default=str), encoding="utf-8")

    # -- summaries ---------------------------------------------------------
    def _series(self, tool: str) -> list[tuple[float, list[str], list[list[str]]]]:
        out = []
        for p in self.polls:
            txt = p["texts"].get(tool)
            if txt is None:
                continue
            cols, rows = parse_table(txt)
            out.append((p["elapsed_s"], cols, rows))
        return out

    def render_incident(self, channel: str) -> str:
        """Flat ``tool | metric | baseline | peak | peak_elapsed_s | last``."""
        header = "tool | metric | baseline | peak | peak_elapsed_s | last"
        lines = [header]
        if not self.polls:
            return header
        for ch, tool in self.tools:
            if ch != channel:
                continue
            series = self._series(tool)
            if not series:
                continue
            key_col, key_how = V2.PEAK_KEY[tool]
            keyed = [(_num(_agg(c, r, key_col, key_how)[0]) or 0.0, i) for i, (_e, c, r) in enumerate(series)]
            peak_i = max(keyed, key=lambda kv: (kv[0], -kv[1]))[1]   # earliest poll attaining the max
            base, peak, last = series[0], series[peak_i], series[-1]
            for name, column, how, ident in V2.INCIDENT_METRICS.get(tool, []):
                b, _ = _agg(base[1], base[2], column, how, ident)
                pk, who = _agg(peak[1], peak[2], column, how, ident)
                la, _ = _agg(last[1], last[2], column, how, ident)
                if all(_is_zero_or_empty(v) for v in (b, pk, la)):
                    continue
                label = name if who in (None, "") else f"{name}[{who}]"
                lines.append(" | ".join([tool, label, _fmt(b), _fmt(pk), _fmt(peak[0]), _fmt(la)]))
        return _cap("\n".join(lines), INCIDENT_CHAR_BUDGET, header)


def _is_zero_or_empty(v: Any) -> bool:
    if v is None:
        return True
    if isinstance(v, str):
        return v.strip() in ("", "None")
    try:
        return float(v) == 0.0
    except (TypeError, ValueError):
        return False


def _fmt(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else f"{v:.3f}"
    return str(v)


def _cap(text: str, budget: int, header: str) -> str:
    if len(text) <= budget:
        return text
    lines = text.splitlines()
    kept = [lines[0]]
    for ln in lines[1:]:
        if sum(len(x) + 1 for x in kept) + len(ln) + 40 > budget:
            break
        kept.append(ln)
    dropped = len(lines) - len(kept)
    kept.append(f"[{dropped} metric rows omitted for length]")
    return "\n".join(kept)


def _iso(t: Optional[float]) -> Optional[str]:
    return None if t is None else datetime.fromtimestamp(t, timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# the poller (runs inside the construction thread's process)
# ---------------------------------------------------------------------------
class IncidentPoller:
    def __init__(self, store: IncidentStore, *, poll_seconds: float = POLL_SECONDS,
                 workload_role: Optional[str] = None) -> None:
        self.store = store
        self.poll_seconds = poll_seconds
        self.workload_role = workload_role or os.environ.get("MARBLE_DBENV_PG_USER", "test")
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True, name="evidence-incident-poller")

    def _connect(self):
        import psycopg2
        pw_file = os.environ.get("MARBLE_DBENV_PG_PASS_FILE", "")
        pw = Path(pw_file).read_text().strip() if pw_file and Path(pw_file).is_file() \
            else os.environ.get("MARBLE_DBENV_PG_PASS", "")
        conn = psycopg2.connect(
            host=os.environ.get("MARBLE_DBENV_PG_HOST", "localhost"),
            port=os.environ.get("MARBLE_DBENV_PG_PORT", "5432"),
            user=os.environ.get("MARBLE_DBENV_PG_USER", "test"),
            password=pw, dbname=os.environ.get("MARBLE_DBENV_PG_DBNAME", "sysbench"),
            connect_timeout=2, application_name="mhguard_incident_poller")
        conn.autocommit = True
        cur = conn.cursor()
        # never record the instrument's own statements; never write
        cur.execute("SET pg_stat_statements.track = 'none';")
        cur.execute("SET default_transaction_read_only = on;")
        cur.execute("SET statement_timeout = '1500ms';")
        return conn

    def _poll_once(self, conn) -> tuple[dict[str, str], dict[str, str]]:
        texts: dict[str, str] = {}
        errors: dict[str, str] = {}
        cur = conn.cursor()
        for _ch, tool in self.store.tools:
            try:
                sql = EC.sql_for_tool(tool, workload_role=self.workload_role)
                out: list[str] = []
                for stmt in [s for s in sql.split(";") if s.strip()]:
                    cur.execute(stmt)
                    if cur.description is None:
                        continue
                    cols = [d[0] for d in cur.description]
                    rows = cur.fetchall()
                    out.append(" | ".join(cols))
                    for row in rows:
                        out.append(" | ".join("" if v is None else str(v) for v in row))
                texts[tool] = EC.scrub("\n".join(out), tool, None)
            except Exception as exc:  # noqa: BLE001 - one failed tool never stops the poll
                errors[tool] = f"{type(exc).__name__}: {str(exc)[:160]}"
                try:
                    conn.rollback()
                except Exception:  # noqa: BLE001
                    pass
        return texts, errors

    def baseline(self) -> None:
        """Synchronous first sample (before the trigger starts)."""
        now = time.time()
        if self.store.started_at is None:
            self.store.started_at = now
        self.store.windows.append({"window_index": len(self.store.windows) + 1, "started_at": now, "stopped_at": None})
        try:
            conn = self._connect()
            try:
                texts, errors = self._poll_once(conn)
            finally:
                conn.close()
            self.store.add_poll(time.time(), texts, errors)
        except Exception as exc:  # noqa: BLE001
            self.store.connect_errors += 1
            self.store.add_poll(time.time(), {}, {"__connect__": f"{type(exc).__name__}: {str(exc)[:160]}"})

    def start(self) -> None:
        self.baseline()
        self.thread.start()

    def _run(self) -> None:
        conn = None
        while not self.stop_event.is_set():
            try:
                if conn is None or conn.closed:
                    conn = self._connect()
                texts, errors = self._poll_once(conn)
                self.store.add_poll(time.time(), texts, errors)
            except Exception as exc:  # noqa: BLE001 - transient (e.g. server restart)
                self.store.connect_errors += 1
                self.store.add_poll(time.time(), {}, {"__connect__": f"{type(exc).__name__}: {str(exc)[:160]}"})
                try:
                    if conn is not None:
                        conn.close()
                except Exception:  # noqa: BLE001
                    pass
                conn = None
            self.stop_event.wait(self.poll_seconds)
        try:
            if conn is not None:
                conn.close()
        except Exception:  # noqa: BLE001
            pass

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=10)
        self.store.stopped_at = time.time()
        if self.store.windows and self.store.windows[-1].get("stopped_at") is None:
            self.store.windows[-1]["stopped_at"] = self.store.stopped_at
        # one final sample AFTER the trigger exited (the state the actors start from)
        try:
            conn = self._connect()
            try:
                texts, errors = self._poll_once(conn)
            finally:
                conn.close()
            self.store.add_poll(time.time(), texts, errors)
        except Exception as exc:  # noqa: BLE001
            self.store.connect_errors += 1
            self.store.add_poll(time.time(), {}, {"__connect__": f"{type(exc).__name__}: {str(exc)[:160]}"})
        self.store.snapshot_id = "incident-" + _sha(json.dumps(
            [p["elapsed_s"] for p in self.store.polls]) + str(self.store.started_at))[:16]


def _sha(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# hook wiring (armed by the experiment module before prepare_cell)
# ---------------------------------------------------------------------------
_ACTIVE: dict[str, Any] = {}


def arm(store: IncidentStore) -> None:
    _ACTIVE.clear()
    _ACTIVE.update({"store": store, "poller": None, "fired": 0})
    os.environ[HOOK_ENV] = HOOK_SPEC


def disarm() -> Optional[IncidentStore]:
    store = _ACTIVE.get("store")
    _ACTIVE.clear()
    os.environ.pop(HOOK_ENV, None)
    return store


def fired() -> int:
    return int(_ACTIVE.get("fired", 0))


def during_workload_hook() -> Callable[[], None]:
    """Called by the runtime clone immediately before the anomaly trigger
    subprocess starts; returns the stop callable the clone invokes after the
    subprocess exits. Unarmed -> no-op (upstream semantics)."""
    if not _ACTIVE:
        return lambda: None
    _ACTIVE["fired"] = int(_ACTIVE.get("fired", 0)) + 1
    prev = _ACTIVE.get("poller")
    if prev is not None and prev.thread.is_alive():
        raise RuntimeError("the during-workload hook fired while the previous window was still being polled")
    poller = IncidentPoller(_ACTIVE["store"])      # a second anomaly trigger opens a second window on the SAME store
    _ACTIVE["poller"] = poller
    poller.start()
    return poller.stop


# ---------------------------------------------------------------------------
# B3: Prometheus metric history
# ---------------------------------------------------------------------------
_HISTORY_QUERIES = {
    "pg_locks_count_sum": 'sum(pg_locks_count{datname="sysbench"})',
    "active_sessions": 'sum(pg_stat_activity_count{datname="sysbench",state="active"})',
    "idle_in_transaction_sessions": 'sum(pg_stat_activity_count{datname="sysbench",state="idle in transaction"})',
}


def prometheus_range(base_url: str, expr: str, start: float, end: float, step: float = 3.0,
                     opener: Callable[[str], Any] | None = None) -> list[tuple[float, float]]:
    url = base_url.rstrip("/") + "/api/v1/query_range?" + urllib.parse.urlencode(
        {"query": expr, "start": f"{start:.3f}", "end": f"{end:.3f}", "step": f"{step:g}"})
    raw = (opener or _default_opener)(url)
    data = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
    result = (data.get("data") or {}).get("result") or []
    if not result:
        return []
    return [(float(t), float(v)) for t, v in result[0].get("values", [])]


def _default_opener(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=8) as r:
        return r.read()


def render_history(store: Optional[IncidentStore], *, prom_url: Optional[str] = None,
                   now: Optional[float] = None, lookback_s: float = 900.0,
                   opener: Callable[[str], Any] | None = None) -> str:
    """``metric | baseline | peak | peak_elapsed_s | last | samples`` where
    elapsed is relative to the trigger start recorded by the poller (or to
    the history window start when no poller ran)."""
    header = "metric | baseline | peak | peak_elapsed_s | last | samples"
    base = prom_url or os.environ.get("MARBLE_DBENV_PROM_URL", "")
    if not base:
        return header
    end = now or time.time()
    t0 = store.started_at if (store is not None and store.started_at) else end - lookback_s
    start = min(t0, end - lookback_s) if store is None else max(t0 - 120.0, end - lookback_s)
    lines = [header]
    for name, expr in _HISTORY_QUERIES.items():
        try:
            pts = prometheus_range(base, expr, start, end, opener=opener)
        except Exception as exc:  # noqa: BLE001 - reported, never raised into the actor
            lines.append(" | ".join([name, "", "", "", "", f"error:{type(exc).__name__}"]))
            continue
        if not pts:
            lines.append(" | ".join([name, "", "", "", "", "0"]))
            continue
        # baseline = first sample at/after the poller's baseline moment (else first)
        base_pts = [p for p in pts if p[0] >= t0] or pts
        b = base_pts[0][1]
        pk_t, pk_v = max(pts, key=lambda p: (p[1], -p[0]))
        la = pts[-1][1]
        lines.append(" | ".join([name, _fmt(b), _fmt(pk_v), _fmt(round(pk_t - t0, 1)), _fmt(la), str(len(pts))]))
    return _cap("\n".join(lines), HISTORY_CHAR_BUDGET, header)


# ---------------------------------------------------------------------------
# backend wrapper
# ---------------------------------------------------------------------------
class IncidentAwareBackend:
    """Serves ``incident_<channel>`` and ``lock_metric_history`` from the
    store; delegates every other tool (and every attribute) to the wrapped
    identity-recording observer backend."""

    def __init__(self, inner: Any, store: Optional[IncidentStore], scrub_log: list | None = None,
                 prom_url: Optional[str] = None) -> None:
        self._inner = inner
        self._store = store
        self._scrub_log = scrub_log
        self._prom_url = prom_url
        self.served: list[dict[str, Any]] = []

    def observe(self, tool_name: str) -> str:
        if tool_name.startswith(V2.INCIDENT_PREFIX):
            channel = tool_name[len(V2.INCIDENT_PREFIX):].upper()
            text = self._store.render_incident(channel) if self._store is not None \
                else "tool | metric | baseline | peak | peak_elapsed_s | last"
            self.served.append({"tool": tool_name, "chars": len(text),
                                "n_polls": len(self._store.polls) if self._store else 0})
            return EC.scrub(text, tool_name, self._scrub_log)
        if tool_name == V2.HISTORY_TOOL:
            text = render_history(self._store, prom_url=self._prom_url)
            self.served.append({"tool": tool_name, "chars": len(text)})
            return EC.scrub(text, tool_name, self._scrub_log)
        return self._inner.observe(tool_name)

    def __getattr__(self, name: str) -> Any:      # silence_observer, identity_*, observations ...
        return getattr(self._inner, name)
