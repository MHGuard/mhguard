"""Workload / observer / exporter DB role separation (section D, 2026-08-04).

Session-local `pg_stat_statements.track='none'` is NOT sufficient and this module
does not pretend otherwise. It silences only the session that sets it, while
postgres_exporter keeps scraping from its own sessions and keeps recording
SELECT statements -- which is exactly what the v4 quiet-gap probe measured and
what left the FETCH projections drifting.

The audit found all three consumers collapsing onto ONE role: `test`, which is
also the cluster bootstrap superuser (task18_runtime_spec.TASK_DB_USER). Under
that arrangement no statement filter can distinguish workload from instrument.

This module establishes three distinct roles on the task database:

  WORKLOAD  the role MARBLE's benign and anomaly workload actually uses. It is
            derived from the runtime spec rather than assumed, and if it cannot
            be resolved to exactly one role the caller must stop.
  OBSERVER  MH-Guard's snapshot acquisition. Read-only (pg_monitor), and
            ALTER ROLE ... SET pg_stat_statements.track='none' so its statements
            are never recorded, in every session it opens, permanently.
  EXPORTER  postgres_exporter. Same treatment, so the scrape stops polluting the
            statement history the actors read.

The pg_stat_statements projections then filter on the WORKLOAD role's OID, so
actor-visible evidence contains workload statements only. The filter is by role
OID -- never by task ID, never by root-cause label, never by an answer-bearing
query pattern -- and the raw query text, queryid and userid are never exposed in
actor-visible output.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

OBSERVER_ROLE = "mhguard_observer"
EXPORTER_ROLE = "mhguard_exporter"

# Roles whose statements must never appear in an actor-visible projection.
INSTRUMENT_ROLES = (OBSERVER_ROLE, EXPORTER_ROLE)


class RoleSeparationError(Exception):
    """Raised when the workload role cannot be resolved to exactly one role, or
    a required role/grant could not be established. Never swallowed: an
    unresolved workload role makes every statement filter meaningless."""


def resolve_workload_role(spec: dict) -> str:
    """The role MARBLE's workload actually connects as, taken from the runtime
    spec (single producer: task18_runtime_spec.TASK_DB_USER). Fails closed
    rather than guessing if it is absent or ambiguous."""
    user = ((spec or {}).get("task_db") or {}).get("user")
    if not user or not isinstance(user, str):
        raise RoleSeparationError(
            "cannot resolve the MARBLE workload DB role from the runtime spec; "
            "refusing to build a statement filter on an assumed role")
    return user


def bootstrap_sql(workload_role: str, observer_pw: str, exporter_pw: str) -> list[str]:
    """Idempotent statements creating the two instrument roles.

    Both are LOGIN NOSUPERUSER with pg_monitor (the predefined minimal
    read-only monitoring role) and no write grant on the workload schema, and
    both carry a role-level statement-tracking suppression that applies to
    every session they ever open -- not merely the one that ran SET.
    """
    out: list[str] = []
    for role, pw in ((OBSERVER_ROLE, observer_pw), (EXPORTER_ROLE, exporter_pw)):
        out += [
            f"DO $$BEGIN IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='{role}') "
            f"THEN CREATE ROLE {role} LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE "
            f"PASSWORD '{pw}'; END IF; END$$;",
            f"ALTER ROLE {role} WITH PASSWORD '{pw}' NOSUPERUSER NOCREATEDB NOCREATEROLE;",
            f"GRANT pg_monitor TO {role};",
            # Role-level, so EVERY session of this role is silent.
            f"ALTER ROLE {role} SET pg_stat_statements.track = 'none';",
            # Read-only: connect and read, never write the workload schema.
            f"GRANT CONNECT ON DATABASE sysbench TO {role};",
            f"GRANT USAGE ON SCHEMA public TO {role};",
            f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {role};",
        ]
    out.append(f"-- workload role remains {workload_role}, untouched")
    return out


def workload_filter_sql(workload_role: str) -> str:
    """The SQL fragment restricting a statement projection to the workload role.

    Applied BEFORE the row limit, so instrument statements can never displace
    genuine workload rows out of a LIMIT-bounded projection (the v4 defect: the
    probe's own reads pushed three real workload rows out of a LIMIT 20 view).
    """
    return f"userid = (SELECT oid FROM pg_roles WHERE rolname = '{workload_role}')"


def contract(workload_role: str) -> dict:
    return {
        "workload_role": workload_role,
        "observer_role": OBSERVER_ROLE,
        "exporter_role": EXPORTER_ROLE,
        "instrument_roles_excluded_from_projections": list(INSTRUMENT_ROLES),
        "suppression": "ALTER ROLE ... SET pg_stat_statements.track='none' (role-level)",
        "projection_filter": workload_filter_sql(workload_role),
        "filter_applied_before_limit": True,
        "deterministic_tie_break": "ORDER BY <metric> DESC, queryid ASC",
        "actor_visible_columns_exclude": ["query", "queryid", "userid"],
        "forbidden": ["filtering by task id", "filtering by root-cause label",
                      "answer-bearing query patterns",
                      "removing anomaly workload queries",
                      "actor-visible raw SQL or query text"],
    }


def contract_sha256(workload_role: str) -> str:
    return hashlib.sha256(
        json.dumps(contract(workload_role), sort_keys=True,
                   separators=(",", ":")).encode()).hexdigest()
