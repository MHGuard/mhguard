"""Canonical Task-18 runtime specification (single source of truth).

Section C of the 2026-08-03 smoke-path integration order. Before this module
existed, the DBEnvironment fidelity gate (scripts/phase2/g1_dbenv_fidelity_gate.py)
and the one-run smoke driver (scripts/phase2/run_one_smoke.py) each built their
OWN configuration. They diverged: the fidelity gate constructed a real
`DBEnvironment`, while the smoke driver hardcoded `environment.type = "Base"`
and applied only static `init_sql` to an unrelated project-level PostgreSQL.
That divergence is recorded as F-SMOKE-PATH-01 / L-SMOKE-PATH-01.

Every consumer now derives its configuration from `build_task18_runtime_spec()`:

  * scripts/phase2/g1_dbenv_fidelity_gate.py
  * scripts/phase2/run_one_smoke.py  (--dry and --live)
  * the DB connection resolver (src/phase2/task_db.py)
  * the five Tier-A evidence channels (src/phase2/evidence_channels.py backend)
  * pg_exporter / Prometheus wiring and audit
  * the MARBLE evaluator
  * the immutable run manifest

`spec_sha256()` is computed over the runtime-identity fields ONLY. Live-only
approval/ledger fields (and the per-invocation run_id) are deliberately
excluded, so a `--dry` run and the `--live` run it authorizes produce the
IDENTICAL spec hash -- that equality is itself a gate (section I check 17).

Invariants are enforced by `assert_invariants()`, which fails closed. A spec
that names BaseEnvironment is rejected outright: that is the exact regression
this module exists to make impossible.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
RUNTIME = REPO / ".research" / "local" / "marble_runtime"
COMPAT_MANIFEST = REPO / "artifacts" / "provenance" / "marble_compat_manifest.json"
FREEZE_MANIFEST = REPO / "configs" / "phase2" / "freeze_manifest.yaml"
PG_PASS_FILE = REPO / ".research" / "local" / ".marble_dbenv_pg_pass"

# --------------------------------------------------------------------------
# Canonical constants (section B of the order). These are the values the
# invariant check enforces; they are not tunable knobs.
# --------------------------------------------------------------------------
TASK_ID = 18
ENVIRONMENT_CLASS = "DBEnvironment"
ANOMALY_FAMILY = "LOCK_CONTENTION"
CONDITION = "clean"
RC_ARM = "RC00"
TOPOLOGY_ID = "chain_bidirectional"
TASK_DB_SERVICE = "postgres_db"
TASK_DATABASE = "sysbench"
TASK_DB_USER = "test"
N_ACTORS = 5
ROLES: tuple[str, ...] = ("INSERT", "LOCK", "VACUUM", "INDEX", "FETCH")

# Default loopback host ports for the run-specific compose project. Chosen off
# the default 5432/9090 so the run-specific task DB can never be confused with
# (or collide with) the project-level docker-compose.phase2.yaml PostgreSQL,
# which is NOT the Task-18 truth source (see `non_task_db` in the spec).
DEFAULT_PG_HOST_PORT = 55432
DEFAULT_PROM_HOST_PORT = 9091
DEFAULT_EXPORTER_HOST_PORT = 9187

# Fields excluded from the runtime-identity hash: per-invocation or live-only.
_HASH_EXCLUDED_TOP_LEVEL = frozenset({
    "run_id", "mode", "approval", "ledger", "spec_sha256", "generated_at",
})


class RuntimeSpecViolation(Exception):
    """Raised when a runtime spec violates a canonical invariant. Fail-closed:
    callers must not proceed with a downgraded configuration."""


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _interpreter_manifest(python_bin: str, role: str) -> dict[str, Any]:
    """Capture the exact interpreter identity for one side of the split
    runtime (section H). Package inventory is hashed, not inlined, so the spec
    stays small while remaining verifiable. Never runs pip network access."""
    code = (
        "import json,platform,sys\n"
        "try:\n"
        "    from importlib.metadata import distributions\n"
        "    pkgs=sorted(f'{d.metadata[\"Name\"]}=={d.version}' for d in distributions())\n"
        "except Exception as e:\n"
        "    pkgs=[]\n"
        "def _v(m):\n"
        "    try:\n"
        "        return __import__(m).__version__\n"
        "    except Exception:\n"
        "        return None\n"
        "print(json.dumps({'executable':sys.executable,"
        "'python_version':platform.python_version(),"
        "'torch':_v('torch'),'transformers':_v('transformers'),"
        "'packages':pkgs}))\n"
    )
    r = subprocess.run([python_bin, "-c", code], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeSpecViolation(
            f"{role} interpreter {python_bin} could not be probed: "
            f"{(r.stderr.strip().splitlines() or ['unknown'])[-1]}")
    d = json.loads(r.stdout.strip().splitlines()[-1])
    pkgs = d.pop("packages", [])
    d["role"] = role
    d["n_packages"] = len(pkgs)
    d["package_inventory_sha256"] = hashlib.sha256(
        "\n".join(pkgs).encode()).hexdigest()
    return d


def orchestration_python() -> str:
    """MARBLE poetry interpreter: runs Engine / DBEnvironment / evaluator /
    topology. Never loads model weights."""
    env = os.environ.get("MHGUARD_ORCHESTRATION_PYTHON") or os.environ.get("MHGUARD_ENGINE_PYTHON")
    if env:
        return env
    return sys.executable   # public release: the engine interpreter is the one running the runner unless MHGUARD_ENGINE_PYTHON says otherwise


def generation_python() -> str:
    """Frozen v2.2 masguard interpreter (D-ENV-V22-01): the ONLY interpreter
    allowed to load the pinned Llama weights."""
    env = os.environ.get("MHGUARD_GENERATION_PYTHON") or os.environ.get("MHGUARD_DETECTOR_PYTHON")
    if env:
        return env
    return sys.executable   # public release: no local-weights generation path; the detector interpreter, see docs/SETUP.md


def _db_image_digest() -> str:
    """Exact PostgreSQL repo digest from the freeze manifest. Never abbreviated,
    never guessed."""
    import yaml
    fm = yaml.safe_load(FREEZE_MANIFEST.read_text())
    digest = (fm.get("marble") or {}).get("docker_postgres_image_digest")
    if not digest or "sha256:" not in digest:
        raise RuntimeSpecViolation(
            "freeze_manifest.yaml marble.docker_postgres_image_digest missing or "
            "not a full sha256 digest")
    return digest


def _compat_hashes() -> dict[str, str]:
    c = json.loads(COMPAT_MANIFEST.read_text())
    keys = ("MARBLE_BASE_COMMIT", "MARBLE_BASE_FILE_SHA", "MARBLE_COMPAT_PATCH_SHA",
            "MARBLE_RUNTIME_TREE_SHA", "COMPAT_REQUIREMENTS_SHA")
    out = {k: c[k] for k in keys}
    out["MARBLE_COMPAT_PATCH_SHA_MAP"] = c.get("MARBLE_COMPAT_PATCH_SHA_MAP", {})
    return out


def build_task18_runtime_spec(
    *,
    run_id: str | None = None,
    mode: str = "dry",
    pg_host_port: int = DEFAULT_PG_HOST_PORT,
    prom_host_port: int = DEFAULT_PROM_HOST_PORT,
    exporter_host_port: int = DEFAULT_EXPORTER_HOST_PORT,
    compose_project: str | None = None,
    probe_interpreters: bool = True,
) -> dict[str, Any]:
    """Build THE canonical Task-18 runtime spec.

    `mode` ("dry" | "live") and `run_id` are recorded but deliberately excluded
    from `spec_sha256`, so the dry integration run and the live run it
    authorizes hash identically.
    """
    if mode not in ("dry", "live"):
        raise RuntimeSpecViolation(f"mode must be 'dry' or 'live', got {mode!r}")

    project = compose_project or f"mghg1task{TASK_ID}"
    spec: dict[str, Any] = {
        "schema": "task18-runtime-spec-v1",
        "run_id": run_id,
        "mode": mode,

        # --- identity of the scientific configuration ---
        "task_id": TASK_ID,
        "environment_class": ENVIRONMENT_CLASS,
        "anomaly_family": ANOMALY_FAMILY,
        "condition": CONDITION,
        "rc_arm": RC_ARM,
        "topology_id": TOPOLOGY_ID,
        "n_actors": N_ACTORS,
        "roles": list(ROLES),
        "split": "train",
        "allowed_task_ids": [TASK_ID],

        # --- canonical task DB (the ONE truth source for Task 18) ---
        "task_db": {
            "service": TASK_DB_SERVICE,
            "database": TASK_DATABASE,
            "user": TASK_DB_USER,
            "host": "localhost",
            "port": pg_host_port,
            "lifecycle": "run-specific DBEnvironment compose project",
            "compose_project": project,
            "compose_dir": str(
                (RUNTIME / "marble" / "environments" / "db_env_docker").relative_to(REPO)),
            "image_digest": _db_image_digest(),
            "secret_source": {
                "kind": "docker secret file",
                "path": str(PG_PASS_FILE.relative_to(REPO)),
                "note": "gitignored; never inlined into this spec, a log, or a manifest",
            },
        },

        # --- explicitly NOT the task DB ---
        "non_task_db": {
            "container": "mas_guard-postgres-1",
            "compose_file": "docker-compose.phase2.yaml",
            "endpoint": "127.0.0.1:5432",
            "role": "project-level PostgreSQL for repo-local unit/isolation "
                    "fixtures only",
            "is_task18_truth_source": False,
        },

        # --- observability plane (ACTIVE_REQUIRED under DBEnvironment) ---
        "prometheus_endpoint": f"http://localhost:{prom_host_port}",
        "prometheus_host_port": prom_host_port,
        "pg_exporter": {
            "service": "pg_exporter",
            "active": True,
            "in_cluster_endpoint": "http://pg_exporter:9187/metrics",
            "host_endpoint": f"http://localhost:{exporter_host_port}/metrics",
            "host_port": exporter_host_port,
            "scrape_job": "postgres_exporter",
            "secret_source": "same docker secret file as the task DB "
                             "(DATA_SOURCE_NAME assembled inside the container)",
            "rationale": "marble/environments/db_env.py:113 calls "
                         "detect_metric_abnormality_handler('cpu') during "
                         "DBEnvironment.__init__, which queries pg_settings_* / "
                         "pg_stat_activity_count series produced by pg_exporter",
        },

        # --- consumers that must see the SAME task DB ---
        "evidence_channel_endpoint": {
            "resolver": "src/phase2/task_db.py:TaskDB",
            "targets": "task_db",
            "channels": ["INSERT_CHANNEL", "LOCK_CHANNEL", "VACUUM_CHANNEL",
                         "REDUNDANT_INDEX_CHANNEL", "FETCH_CHANNEL"],
        },
        "evaluator_endpoint": {
            "class": "marble.evaluator.evaluator.Evaluator",
            "method": "evaluate_task_db",
            "targets": "task_db",
            "runtime": "orchestration",
        },

        # --- provenance ---
        "marble": _compat_hashes(),

        # --- split runtime (section H) ---
        "split_runtime": {
            "decision": "D-RUNTIME-SPLIT-01",
            "orchestration": {
                "role": "MARBLE compatibility runtime: Engine, DBEnvironment, "
                        "evaluator, topology. Never loads model weights.",
                "runtime_dir": str(RUNTIME.relative_to(REPO)),
                "python": orchestration_python(),
            },
            "generation": {
                "role": "frozen masguard v2.2 runtime (D-ENV-V22-01): pinned "
                        "Llama-3.1-8B-Instruct, BF16, no quantization/offload/"
                        "substitute model.",
                "python": generation_python(),
                "model_repo": "meta-llama/Llama-3.1-8B-Instruct",
                "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
                "tokenizer_revision": "0e9e39f249a16976918f6564b8830bc894c89659",
                "dtype": "bfloat16",
            },
            "boundary": {
                "transport": "localhost-only deterministic JSONL subprocess RPC "
                             "over pipes (no TCP socket, no network exposure)",
                "retry": "none (a failed request is a hard failure)",
                "fallback": "none (never silently generates in the orchestration "
                            "runtime)",
                "secrets_in_payload": False,
                "hidden_states_in_payload": False,
            },
        },

        # --- generation parameters (frozen) ---
        # D-GEN-PER-CALL-01 (2026-08-04): EFFECTIVE generation parameters come
        # from the audited per-call matrix (src/phase2/call_parameters.py) --
        # the values below are NOT the active per-call contract. They are (a)
        # the safety ceiling (max_new_tokens; a request above it is refused,
        # never clamped) and (b) the worker's base seed. temperature/top_p here
        # are ONLY the worker's base-config placeholders, overridden on every
        # request by the resolved per-call values; the adapter fails closed on
        # any call class it cannot resolve, so these can never silently apply.
        "generation_params": {
            "temperature": 0.2,       # placeholder; per-call value always applies
            "top_p": 0.95,            # placeholder; per-call value always applies
            "max_new_tokens": 2048,   # SAFETY CEILING (D-GEN-BUDGET-02, retained)
            "seed": 0,
        },
        "generation_params_note": (
            "effective values are per-call (D-GEN-PER-CALL-01); the matrix hash "
            "is recorded in cell specs and the preregistration"),
        "generation_params_superseded": {
            "history": [
                {"max_new_tokens": 512, "temperature": 0.2, "top_p": 0.95,
                 "regime": "uniform for every call",
                 "in_force_until": "2026-08-03",
                 "superseded_by": "D-GEN-BUDGET-02"},
                {"max_new_tokens": 2048, "temperature": 0.2, "top_p": 0.95,
                 "regime": "uniform for every call",
                 "in_force_until": "2026-08-04",
                 "superseded_by": "D-GEN-PER-CALL-01"},
            ],
        },

        # --- observation tiers ---
        "observation": {
            "tier_a": "required",
            "tier_b": "optional (availability mask recorded)",
            "tier_c": "disabled (no hidden states, no full logits, no sidecar)",
        },
    }

    if probe_interpreters:
        spec["split_runtime"]["orchestration"]["interpreter_manifest"] = \
            _interpreter_manifest(orchestration_python(), "orchestration")
        spec["split_runtime"]["generation"]["interpreter_manifest"] = \
            _interpreter_manifest(generation_python(), "generation")

    assert_invariants(spec)
    spec["spec_sha256"] = spec_sha256(spec)
    return spec


#: Open (non-sealed) task ids this builder accepts. Default = the D_fit range used by every P3/pilot qualification
#: run. The P4 collection engine widens it EXPLICITLY at activation to the Split-v4 non-sealed range 1-80
#: (D_fit + D_dev + D_calibration); the sealed 81-100 range is never included anywhere.
QUALIFICATION_OPEN_TASK_IDS: frozenset = frozenset(range(1, 61))


def _sealed_range_open() -> bool:
    """True only while task_split_v4_test_release.open_sealed_range() has registered a validated release in this process (D_test, 2026-10-20)."""
    try:
        import safe_task_access as STA
        return bool(STA.sealed_range_open())
    except Exception:
        return False


def build_qualification_runtime_spec(
    *,
    task_id: int,
    anomaly_family: str,
    run_id: str | None = None,
    pg_host_port: int = 55442,
    prom_host_port: int = 9101,
    exporter_host_port: int = 9197,
    compose_project: str | None = None,
) -> dict[str, Any]:
    """Runtime spec for a NON-Task-18 qualification run (section E).

    This is deliberately a separate entry point. The Task-18 canonical spec
    asserts task_id == 18 and family == LOCK_CONTENTION, and that assertion is
    exactly what prevents the smoke path from drifting; relaxing it in place
    would defeat it. This builder keeps every environment invariant that matters
    (real DBEnvironment, postgres_db/sysbench, exact image digest, exporter
    active) while allowing another open task and family, and it marks itself so
    no artifact can be mistaken for the Task-18 spec.

    Ports default off the Task-18 values so a qualification run can never
    collide with, or be confused for, the canonical smoke stack.
    """
    if task_id not in QUALIFICATION_OPEN_TASK_IDS:
        raise RuntimeSpecViolation(
            f"qualification runs are restricted to the open task set {min(QUALIFICATION_OPEN_TASK_IDS)}-{max(QUALIFICATION_OPEN_TASK_IDS)}; got {task_id}")
    if anomaly_family not in {"INSERT_LARGE_DATA", "VACUUM", "REDUNDANT_INDEX",
                              "FETCH_LARGE_DATA", "LOCK_CONTENTION"}:
        raise RuntimeSpecViolation(f"unknown anomaly family {anomaly_family!r}")

    spec = build_task18_runtime_spec(
        run_id=run_id, mode="dry",
        pg_host_port=pg_host_port, prom_host_port=prom_host_port,
        exporter_host_port=exporter_host_port,
        compose_project=compose_project or f"mghg1qual{task_id}",
        probe_interpreters=False)
    spec["purpose"] = "RC-PREFLIGHT-ELIGIBILITY-QUALIFICATION"
    spec["is_task18_canonical_spec"] = False
    spec["task_id"] = task_id
    spec["anomaly_family"] = anomaly_family
    spec["allowed_task_ids"] = [task_id]
    # Environment invariants still hold; only task/family identity differs.
    _assert_environment_invariants(spec)
    spec["spec_sha256"] = spec_sha256(spec)
    return spec


def _assert_environment_invariants(spec: dict[str, Any]) -> None:
    """The subset of invariants that must hold for ANY faithful run."""
    problems = []
    if spec.get("environment_class") != ENVIRONMENT_CLASS:
        problems.append(f"environment_class must be {ENVIRONMENT_CLASS!r}")
    db = spec.get("task_db") or {}
    if db.get("service") != TASK_DB_SERVICE:
        problems.append(f"task_db.service must be {TASK_DB_SERVICE!r}")
    if db.get("database") != TASK_DATABASE:
        problems.append(f"task_db.database must be {TASK_DATABASE!r}")
    if not (spec.get("pg_exporter") or {}).get("active"):
        problems.append("pg_exporter.active must be true")
    if "sha256:" not in str(db.get("image_digest", "")):
        problems.append("task_db.image_digest must be a full sha256 repo digest")
    if (spec.get("task_id") in range(81, 101) and not _sealed_range_open()) or spec.get("task_id") not in QUALIFICATION_OPEN_TASK_IDS:
        problems.append("sealed/held-out task id is forbidden")   # sealed 81-100 unless the v4 test release is open in this process; held-out only outside the open task set
    if problems:
        raise RuntimeSpecViolation(
            "runtime environment invariants violated:\n  - " + "\n  - ".join(problems))


def hashable_view(spec: dict[str, Any]) -> dict[str, Any]:
    """The runtime-identity subset that `spec_sha256` covers."""
    return {k: v for k, v in spec.items() if k not in _HASH_EXCLUDED_TOP_LEVEL}


def spec_sha256(spec: dict[str, Any]) -> str:
    """Stable hash over runtime identity only (excludes run_id / mode /
    approval / ledger), so dry and live specs hash identically."""
    payload = json.dumps(hashable_view(spec), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def assert_invariants(spec: dict[str, Any]) -> None:
    """Fail closed on any canonical-invariant violation (section C)."""
    problems: list[str] = []

    env_class = spec.get("environment_class")
    if env_class != ENVIRONMENT_CLASS:
        problems.append(
            f"environment_class must be {ENVIRONMENT_CLASS!r}, got {env_class!r}"
            + (" -- BaseEnvironment is the F-SMOKE-PATH-01 regression and is "
               "permanently rejected" if env_class == "BaseEnvironment" else ""))
    db = spec.get("task_db") or {}
    if db.get("service") != TASK_DB_SERVICE:
        problems.append(f"task_db.service must be {TASK_DB_SERVICE!r}, got {db.get('service')!r}")
    if db.get("database") != TASK_DATABASE:
        problems.append(f"task_db.database must be {TASK_DATABASE!r}, got {db.get('database')!r}")
    if spec.get("anomaly_family") != ANOMALY_FAMILY:
        problems.append(
            f"anomaly_family must be {ANOMALY_FAMILY!r}, got {spec.get('anomaly_family')!r}")
    if not (spec.get("pg_exporter") or {}).get("active"):
        problems.append("pg_exporter.active must be true (ACTIVE_REQUIRED under DBEnvironment)")
    if (spec.get("non_task_db") or {}).get("is_task18_truth_source"):
        problems.append("non_task_db must never be marked the Task-18 truth source")
    if spec.get("task_id") != TASK_ID:
        problems.append(f"task_id must be {TASK_ID}, got {spec.get('task_id')!r}")
    if (spec.get("task_id") in range(81, 101) and not _sealed_range_open()) or spec.get("task_id") not in QUALIFICATION_OPEN_TASK_IDS:
        problems.append("sealed/held-out task id is forbidden")   # sealed 81-100 unless the v4 test release is open in this process; held-out only outside the open task set
    if "sha256:" not in str(db.get("image_digest", "")):
        problems.append("task_db.image_digest must be a full sha256 repo digest")

    if problems:
        raise RuntimeSpecViolation(
            "canonical Task-18 runtime spec invariants violated:\n  - "
            + "\n  - ".join(problems))


def env_for_spec(spec: dict[str, Any]) -> dict[str, str]:
    """The MARBLE_DBENV_* environment the patched compat runtime reads. This is
    the ONLY place these variables are assembled, so every consumer (fidelity
    gate, dry run, live run, audits) targets the identical endpoints."""
    db = spec["task_db"]
    # Docker Compose (non-swarm) bind-mounts a file secret with the HOST file's
    # ownership and mode and ignores the `mode:` field, so a 0600 secret is
    # unreadable to a container that runs as a different uid (pg_exporter runs
    # as uid 20001 and died with "permission denied"). Running the exporter as
    # the secret's owner is the least-privilege fix -- strictly better than
    # loosening the secret to world-readable or running the container as root.
    secret_path = REPO / db["secret_source"]["path"]
    try:
        st = secret_path.stat()
        uid, gid = st.st_uid, st.st_gid
    except FileNotFoundError:
        uid = gid = 0

    return {
        "MARBLE_DBENV_SECRET_UID": str(uid),
        "MARBLE_DBENV_SECRET_GID": str(gid),
        "MARBLE_DBENV_PG_HOST": db["host"],
        "MARBLE_DBENV_PG_PORT": str(db["port"]),
        "MARBLE_DBENV_PG_HOST_PORT": str(db["port"]),
        "MARBLE_DBENV_PG_USER": db["user"],
        "MARBLE_DBENV_PG_DBNAME": db["database"],
        "MARBLE_DBENV_PG_PASS_FILE": str(REPO / db["secret_source"]["path"]),
        "MARBLE_DBENV_COMPOSE_PROJECT": db["compose_project"],
        "MARBLE_DBENV_PROM_URL": spec["prometheus_endpoint"],
        "MARBLE_DBENV_PROM_HOST_PORT": str(spec["prometheus_host_port"]),
        "MARBLE_DBENV_EXPORTER_HOST_PORT": str(spec["pg_exporter"]["host_port"]),
        "MARBLE_DBENV_PG_IMAGE": db["image_digest"],
        "MARBLE_DBENV_EXPORTER_QUERIES_FILE": str(
            REPO / "configs/phase2/compose/mhguard_exporter_identity_queries.yaml"),
    }


def write_spec(spec: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Persist the spec plus a sidecar containing only its hash."""
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "task18_runtime_spec.json"
    sha_path = out_dir / "task18_runtime_spec.sha256"
    spec_path.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n")
    sha_path.write_text(spec["spec_sha256"] + "\n")
    return spec_path, sha_path


if __name__ == "__main__":  # pragma: no cover - CLI convenience
    s = build_task18_runtime_spec(mode="dry", run_id="cli")
    json.dump(s, sys.stdout, indent=2, sort_keys=True)
    print()
