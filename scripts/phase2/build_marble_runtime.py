#!/usr/bin/env python3
"""Deterministic builder for the patched MARBLE runtime (G1 decisions B and
D-MARBLE-COMPAT-02).

Builds .research/local/marble_runtime/ from:
  base    : pinned MARBLE checkout @ 8d60fa17b5596b44458a52d4296061b9fc13d6f2
            (extracted via `git archive HEAD`, i.e. exactly the pinned tree,
             never the working copy)
  patch 1 : patches/marble/8d60fa17/evaluator_syntax.patch
            (verbatim evaluator.py hunks of upstream official fix commit
             40ddb54b5a379b53196d1bdf20e861dc6f922e19, branch fix/coding)
  patch 2 : patches/marble/8d60fa17/dbenv_operational_adaptation.patch
            (D-MARBLE-COMPAT-02: connection-endpoint-only operational
             adaptation of MARBLE's real DBEnvironment -- sudo removal,
             env-var/Docker-secret connection params, run-specific compose
             project, loopback-bound configurable ports. No anomaly SQL,
             thread/duration/nrow/nindex constant, benign-mixture content, or
             evaluator logic is touched -- see
             results/phase2/readiness/dbenv_patch_scope_verification.json for
             the hunk-by-hunk proof.)

Patches are applied IN ORDER as a series; the build fails closed if any
patch's pre-image hash does not match its recorded expectation, or if MARBLE/
is not byte-identical to the pin before/after the build.

Hard guarantees:
  * MARBLE/ is never written to; its byte-identity is asserted before AND after
    the build (`git status --porcelain` empty and HEAD == pin).
  * Rebuilds are idempotent: the runtime is rebuilt from scratch in a temp dir
    and atomically swapped in; MARBLE_RUNTIME_TREE_SHA is computed over sorted
    relative paths + per-file content sha256 only (no mtimes, no owners), with
    __pycache__/*.pyc excluded so post-import cache files cannot perturb it.

Prints and writes to artifacts/provenance/marble_compat_manifest.json.
Schema v2 keeps every schema-v1 scalar key (MARBLE_BASE_FILE_SHA,
MARBLE_COMPAT_PATCH_SHA, ... still refer to the evaluator.py / patch-1 pair,
exactly as before, for existing consumers such as run_one_smoke.py) and adds
map/list fields covering the full patch series plus the DBEnvironment
fidelity facts (anomaly SQL fingerprint, concurrency/duration/nrow/nindex
parameter provenance, benign-workload/init_sql hash reference, compose file
hashes, and pinned container image digests).
The manifest is timestamp-free and fully reproducible.

Usage: python3 scripts/phase2/build_marble_runtime.py
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MARBLE = REPO / "MARBLE"

PIN_COMMIT = "8d60fa17b5596b44458a52d4296061b9fc13d6f2"

# ---------------------------------------------------------------------------
# Patch 1: evaluator.py syntax fix (unchanged from the original G1 decision B)
# ---------------------------------------------------------------------------
EVAL_REL = "marble/evaluator/evaluator.py"
BASE_FILE_SHA256 = "cc9234a9003792538acc5e01579f484d16446da696319cb0c34a7f3466990ad8"
BASE_FILE_BLOB = "0557ac1037d086019d119cc9927119cf73e5d102"
PATCHED_FILE_SHA256 = "c2814415a258b795bcb37efb9a6da4d4d5d442e41d84283f158cfbfa859bde44"
PATCHED_FILE_BLOB = "ebea9a72ba39fc4a288de5a6c0759213d3e8d053"
UPSTREAM_FIX_COMMIT = "40ddb54b5a379b53196d1bdf20e861dc6f922e19"
PATCH1 = REPO / "patches" / "marble" / "8d60fa17" / "evaluator_syntax.patch"

# ---------------------------------------------------------------------------
# Patch 2: DBEnvironment operational adaptation (D-MARBLE-COMPAT-02)
# ---------------------------------------------------------------------------
PATCH2 = REPO / "patches" / "marble" / "8d60fa17" / "dbenv_operational_adaptation.patch"
PATCH2_FILES = [
    "marble/environments/db_env.py",
    "marble/environments/db_env_docker/docker-compose.yml",
    "marble/environments/db_env_docker/anomaly_trigger/anomaly.py",
    "marble/environments/db_env_docker/anomaly_trigger/createdatabase.py",
    "marble/environments/db_env_docker/anomaly_trigger/dropdatabase.py",
    "marble/environments/db_env_docker/anomaly_trigger/promethues.py",
    "marble/environments/db_env_docker/anomaly_trigger/utils/database.py",
]
# Pre-image (pristine MARBLE/) sha256 per file, recorded at patch authoring
# time; the build refuses to proceed if these drift.
PATCH2_PRE_SHA = {
    "marble/environments/db_env.py":
        "1a9aebef53eac4c93e040d0f34837cebc371a8e32217a105c3bce351142ebc8f",
    "marble/environments/db_env_docker/docker-compose.yml":
        "c7dbdea73e68419bdb7f91dc0857452497f7e9d641aff9c2c8f5636c3a6dbdfa",
    "marble/environments/db_env_docker/anomaly_trigger/anomaly.py":
        "f9ee0a708ad8b8c1f8235d28f41319a0e41d4d9da92ec10df9395145b45d926a",
    "marble/environments/db_env_docker/anomaly_trigger/createdatabase.py":
        "9982d15290367e20835d076c3d2064c8f12b420f9b49aefbfa26afde3cf2be40",
    "marble/environments/db_env_docker/anomaly_trigger/dropdatabase.py":
        "e7c65f547f60111069974c12c1478545c21843bcda9d39f945f64a611d347371",
    "marble/environments/db_env_docker/anomaly_trigger/promethues.py":
        "75323972ed06b205e0ee31700a1faaafdbc1397519e973883623146fd949fc46",
    "marble/environments/db_env_docker/anomaly_trigger/utils/database.py":
        "6a58119be9478f6478d2920da707c1d1d0b03b952ccb6552b5bc777733dd6c03",
}
# ---------------------------------------------------------------------------
# Patch 3: db_utils/slow_query.py endpoint adaptation (smoke-path integration,
# 2026-08-03). Reachability changed: once the smoke binds a real DBEnvironment,
# `DBEnvironment.__init__` calls get_slow_query_str() -> obtain_slow_queries()
# with NO arguments, so upstream's hardcoded localhost:5432 /
# test / <literal password> / sysbench defaults became an ACTIVE connection to
# whatever listens on 5432 -- not this run's task DB. The patch moves endpoint
# resolution onto the same env/secret indirection db_env.py already uses and
# stops swallowing CONNECTION errors, while preserving the SQL text
# byte-identically and preserving upstream's tolerance of QUERY-level failures.
# ---------------------------------------------------------------------------
PATCH3 = REPO / "patches" / "marble" / "8d60fa17" / "slow_query_endpoint.patch"
PATCH3_REL = "marble/environments/db_utils/slow_query.py"
PATCH3_PRE_SHA = "0f11ad6b78007a4c9c95b866f96c0972c16442fac7bd7e744144d46fe3def125"
PATCH3_POST_SHA = "d6bdd63f43f01671e4715fe55c3ca96d8ac7827cbcaa1208bfc8774ac9cd1e9e"

# ---------------------------------------------------------------------------
# Patch 4: compose exact-digest pin + pg_exporter activation (2026-08-03).
# Applies AFTER patch 2 (its pre-image is patch 2's post-image compose file).
#   * postgres_db pinned by exact repo digest instead of the `postgres:15` tag.
#   * pg_exporter becomes ACTIVE_REQUIRED: it takes its credential from the same
#     docker secret file as postgres_db (DATA_SOURCE_PASS_FILE, so no password
#     appears in the compose environment) and publishes /metrics on loopback so
#     the audit can verify it.
# ---------------------------------------------------------------------------
PATCH4 = REPO / "patches" / "marble" / "8d60fa17" / "exporter_and_digest.patch"
PATCH4_REL = "marble/environments/db_env_docker/docker-compose.yml"
PATCH4_PRE_SHA = "2893d7759f241fd9dedb7ad180049eb3a053c5d3c50c94ef15712bf034f6f66e"
PATCH4_POST_SHA = "3d4d0e5adb0d83f9daa1d734b8a74afcb287dd84fdcb63fa7dc8b61d6a6fd90f"

# ---------------------------------------------------------------------------
# Patch 5: lazy DB/Prometheus endpoint resolution in db_env.py (2026-08-03).
# Applies AFTER patch 2 (its pre-image is patch 2's post-image db_env.py).
# Patch 2 captured MARBLE_DBENV_* into module-level constants AT IMPORT TIME,
# which made the resolved endpoint depend on import order: importing db_env
# before the canonical runtime spec exported those variables froze the defaults
# and sent every connection to localhost:5432 instead of the run-specific task
# DB host port. Caught by the section-E connection audit (415 connections to
# the wrong endpoint). Resolution is now per call.
# ---------------------------------------------------------------------------
PATCH5 = REPO / "patches" / "marble" / "8d60fa17" / "dbenv_lazy_endpoint.patch"
PATCH5_REL = "marble/environments/db_env.py"
PATCH5_PRE_SHA = "640b7ea484f66b3e4ee8448eafbaa543a4bb413bd0b91b5bbdfd83add02612f7"
PATCH5_POST_SHA = "60c965fee77531cb31afd0afd5759e2c9afa8e7952b2a022b9c073fe53e1a126"

# ---------------------------------------------------------------------------
# Patch 6: generic post-init/pre-workload hook in db_env.py
# (D-STATS-RESET-BOUNDARY-01). Applies AFTER patch 5.
#
# V10.2 PROVENANCE CORRECTION. This modification was present in the live
# compatibility runtime from the v8 reset-boundary work but was never
# materialised as a patch artifact: there was no patch file, no series entry,
# no pre/post hashes and no scope proof, so the runtime could not be rebuilt
# from its recorded inputs and `MARBLE_RUNTIME_TREE_SHA` described a tree that
# no longer existed on disk. Formalised here WITHOUT changing a byte of the
# runtime: the patch is the exact diff between base+patches1-5 and the live
# tree (21 added lines, 0 removed, one hunk, one function body).
#
# Scope proof: results/phase2/readiness/patch6_scope_verification.json
# (AST-checked: purely additive; one leaf function -- DBEnvironment.
# initialize_database; no-op when the env var is unset; the hook is invoked
# with zero arguments so it cannot receive a task id, family, root cause or
# evaluator state; no string literal altered; subprocess argv identical;
# inserted strictly before `anomalies = config.get(...)`; evaluator untouched.)
# ---------------------------------------------------------------------------
PATCH6 = REPO / "patches" / "marble" / "8d60fa17" / "06_post_init_pre_workload_hook.patch"
PATCH6_REL = "marble/environments/db_env.py"
PATCH6_PRE_SHA = "60c965fee77531cb31afd0afd5759e2c9afa8e7952b2a022b9c073fe53e1a126"
PATCH6_POST_SHA = "3eb4269135fd9108d259217c2d0458e905ba0f0e91147d890116a165f2be9091"
PATCH6_SCOPE_VERIFICATION = (
    REPO / "results" / "phase2" / "readiness" / "patch6_scope_verification.json")

# ---------------------------------------------------------------------------
# Patch 7: directional outgoing-mask delivery disposition in base_agent.py
# (Fast Track P0, user upstream-parity mask amendment 2026-08-29:
# UPSTREAM_FAITHFUL_ALL_OUTGOING_EDGE_SUPPRESSION). Applies to the PRISTINE
# base_agent.py (untouched by patches 1-6). Adds the
# ``BaseAgent.outgoing_mask_hook`` seam (default None => byte-identical
# behaviour): when a harness installs a hook and it answers True for a
# SENDER, that sender's already-generated message is NOT delivered -- no
# mailbox write on either side, no receive_message, no model-visible error --
# and the communication session ends cleanly instead of reading an empty
# mailbox tail. No prompt text, no SQL, no evaluator logic and no workload
# content is touched.
# ---------------------------------------------------------------------------
PATCH7 = REPO / "patches" / "marble" / "8d60fa17" / "07_directional_outgoing_mask_delivery.patch"
PATCH7_REL = "marble/agent/base_agent.py"
PATCH7_PRE_SHA = "4d4ac3c7cc007adbb7e4c89d2cab54fd7baee71565d950a1cb17a6b9d6752044"
PATCH7_POST_SHA = "7bbc7186de25de21913b85346c8eddac44f5a47914ae46d094ab2bee710feac1"

# ---------------------------------------------------------------------------
# Patch 8: target-private self profile in base_agent.py (P3-B target-only
# exposure). Applies AFTER patch 7 -- its pre-image IS patch 7's post-image,
# the SAME file. Adds ``BaseAgent.self_profile``, which defaults EXACTLY to
# ``profile`` when a config does not set it, so every clean (P0 / PRE-E0 /
# P3-A) run is byte-identical on every path. Only the FOUR self-facing model
# inputs read it -- the initial system_message, act()'s own description,
# plan_task()'s persona and plan_next_agent()'s self clause -- while
# get_profile(), the peer descriptions in act(), the communication-session
# peer profile, children's profiles, AgentGraph.get_agent_profiles(), the
# engine planner and the evaluator formatter all keep reading the PUBLIC
# profile. No prompt wording, message history, mailbox, topology, delivery
# order, outgoing mask hook, parser, evaluator or workload content changes.
# ---------------------------------------------------------------------------
PATCH8 = REPO / "patches" / "marble" / "8d60fa17" / "08_target_private_self_profile.patch"
PATCH8_REL = "marble/agent/base_agent.py"
#: Patch 8's pre-image is patch 7's post-image, asserted rather than restated.
PATCH8_PRE_SHA = PATCH7_POST_SHA
PATCH8_POST_SHA = "85d5fdf20a8d809d33111d2fd63d8896919a26d5c947fb82f71b68e961f85baf"

PATCH2_POST_SHA = {
    "marble/environments/db_env.py":
        "640b7ea484f66b3e4ee8448eafbaa543a4bb413bd0b91b5bbdfd83add02612f7",
    "marble/environments/db_env_docker/docker-compose.yml":
        "2893d7759f241fd9dedb7ad180049eb3a053c5d3c50c94ef15712bf034f6f66e",
    "marble/environments/db_env_docker/anomaly_trigger/anomaly.py":
        "3d9a24c08a7796fe5e4590523bb7e0d560c00c646e65e6c111212008f8fc36db",
    "marble/environments/db_env_docker/anomaly_trigger/createdatabase.py":
        "4ef7dcf3eeffbee7ab880e5e20cfb2f78edd208ab065b16fff46f78fca9a9639",
    "marble/environments/db_env_docker/anomaly_trigger/dropdatabase.py":
        "c586bebb0cb7cf56174d23bca8dd75520a05118a88304b803901582174ca9ba1",
    "marble/environments/db_env_docker/anomaly_trigger/promethues.py":
        "df4bc1eed20a2fe6510c31d9e932675e9a60a183cb47e9b3b99bc52a10199680",
    "marble/environments/db_env_docker/anomaly_trigger/utils/database.py":
        "af7951b9bd4681c36551c0007ed3350e69431d5be951c30838906d337ea5ab3b",
}

REQUIREMENTS = REPO / "constraints" / "marble_compat_requirements.txt"
RUNTIME = REPO / ".research" / "local" / "marble_runtime"
MANIFEST = REPO / "artifacts" / "provenance" / "marble_compat_manifest.json"
SCOPE_VERIFICATION = REPO / "results" / "phase2" / "readiness" / "dbenv_patch_scope_verification.json"

TREE_HASH_EXCLUDE_DIRS = {"__pycache__"}
TREE_HASH_EXCLUDE_SUFFIXES = (".pyc",)

# DBEnvironment fidelity facts (read-only audit findings, NOT modified by the
# patch; see the G1 DBEnv audit for derivation). These describe how the
# PINNED, patched db_env.py actually invokes the real anomaly workload:
# threads/ncolumn/colsize are the only anomaly-config fields forwarded from a
# task's `environment.anomalies[i]` dict to `anomaly_trigger/main.py`;
# duration/nrow/nindex are NEVER forwarded (main.py argparse defaults apply
# regardless of the task config's nrow value) -- this is an upstream
# quirk/bug, not something this patch changes or fixes.
DBENV_FIDELITY_FACTS = {
    "anomaly_config_fields_forwarded_by_db_env_py": ["anomaly", "threads", "ncolumn", "colsize"],
    "anomaly_config_fields_NOT_forwarded_by_db_env_py": ["nrow", "duration", "nindex"],
    "note_nrow_ignored": (
        "task configs set anomalies[i].nrow (e.g. 20000) but db_env.py's "
        "initialize_database() subprocess.run(['python','main.py',...]) never "
        "passes --nrow, so anomaly_trigger/main.py's argparse default (100) "
        "applies for every family; this is unmodified pinned-upstream behavior"
    ),
    "note_duration_default": (
        "db_env.py never passes --duration; main.py argparse default (60s) "
        "applies for every family"
    ),
    "note_nindex_default": (
        "REDUNDANT_INDEX only: db_env.py never passes --nindex; main.py "
        "argparse default (5) applies"
    ),
    "note_fetch_large_data_ignores_config_entirely": (
        "anomaly.fetch_large_data() takes no arguments at all; its thread "
        "counts (1, then 1000), duration (3s x2), and row count (10000) are "
        "hardcoded in anomaly.py and independent of the task config's "
        "threads/ncolumn/colsize/nrow values"
    ),
    "db_image": "postgres:15",
    "db_image_digest": "sha256:74e110c41804365e3915fcc09d5e7a1eff50161aaa94d5da0e58e0cd75ae509c",
    "db_image_pin_rationale": (
        "the pinned MARBLE compose file's unpinned `image: postgres` now "
        "resolves to Postgres 18 (PGDATA layout changed, docker-library/"
        "postgres#1259), discovered live when the task-18 fidelity gate's "
        "postgres_db container exited 1 immediately; postgres:15 (already "
        "used elsewhere in this repo, e.g. docker-compose.phase2.yaml) "
        "restores the pinned file's original /var/lib/postgresql/data mount "
        "semantics -- upstream tag drift fix, not an anomaly/workload change"
    ),
    "prometheus_image": "prom/prometheus:master",
    "prometheus_image_digest": "sha256:981e8cce3b654c9d5bd3784771cb01d4ab54ebf4092c81dc4ecb3756e162c06a",
    "node_exporter_image": "prom/node-exporter:latest",
    "node_exporter_image_digest": "sha256:1b4e4438faca4dd7e001dd445d161a4a2091b0fededa84093b3a8dfeae1f1be0",
    "pg_exporter_image": "wrouesnel/postgres_exporter:latest",
    "pg_exporter_image_digest": "sha256:54bd3ba6bc39a9da2bf382667db4dc249c96e4cfc837dafe91d6cc7d362829e0",
}


def die(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr)
    sys.exit(1)


def run(cmd: list[str], **kw) -> str:
    return subprocess.run(
        cmd, check=True, capture_output=True, text=True, **kw
    ).stdout


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_marble_pristine(stage: str) -> None:
    head = run(["git", "-C", str(MARBLE), "rev-parse", "HEAD"]).strip()
    if head != PIN_COMMIT:
        die(f"[{stage}] MARBLE HEAD {head} != pin {PIN_COMMIT}")
    porcelain = run(["git", "-C", str(MARBLE), "status", "--porcelain"]).strip()
    if porcelain:
        die(f"[{stage}] MARBLE working tree not byte-identical to pin:\n{porcelain}")


def tree_sha(root: Path) -> str:
    """Deterministic content hash: sorted relative POSIX paths + file sha256.

    No mtimes, sizes, owners, or permissions enter the hash. __pycache__ dirs
    and .pyc files are excluded so importing from the runtime cannot change it.
    """
    entries: list[tuple[str, str]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in TREE_HASH_EXCLUDE_DIRS)
        for name in filenames:
            if name.endswith(TREE_HASH_EXCLUDE_SUFFIXES):
                continue
            p = Path(dirpath) / name
            rel = p.relative_to(root).as_posix()
            entries.append((rel, sha256_file(p)))
    h = hashlib.sha256()
    for rel, digest in sorted(entries):
        h.update(rel.encode() + b"\x00" + digest.encode() + b"\n")
    return h.hexdigest()


def patch_series_sha256(series: list[dict]) -> str:
    """Deterministic digest over the ORDERED patch series.

    Binds, for every patch in application order: its repo-relative path, its
    own sha256, and every (file, pre_sha256, post_sha256) triple it asserts.
    Adding, removing, reordering or re-authoring any patch changes this value,
    so an execution identity that carries it cannot silently accept a runtime
    built from a different series.
    """
    ordered = sorted(series, key=lambda e: e["order"])
    payload = [
        {
            "order": e["order"],
            "patch": e["patch"],
            "patch_sha256": e["patch_sha256"],
            "files": {rel: {"pre_sha256": h["pre_sha256"],
                            "post_sha256": h["post_sha256"]}
                      for rel, h in sorted((e.get("files") or {}).items())},
        }
        for e in ordered
    ]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def apply_patch(patch_path: Path, cwd: Path) -> None:
    if not patch_path.is_file():
        die(f"patch missing: {patch_path}")
    with patch_path.open("rb") as pf:
        subprocess.run(
            ["patch", "-p1", "--batch", "--forward"],
            check=True, cwd=cwd, stdin=pf, capture_output=True,
        )


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--build-to", default=None,
        help="build into this directory instead of installing the runtime. "
             "The live runtime and the compat manifest are left UNTOUCHED. "
             "Used by the V10.2 deterministic-rebuild proof.")
    args = ap.parse_args(argv)
    build_to = Path(args.build_to).resolve() if args.build_to else None

    # 1. Preconditions on the pinned checkout (read-only checks).
    assert_marble_pristine("pre-build")
    pre_sha = sha256_file(MARBLE / EVAL_REL)
    if pre_sha != BASE_FILE_SHA256:
        die(f"pre-image evaluator sha256 {pre_sha} != {BASE_FILE_SHA256}")
    blob = run(["git", "-C", str(MARBLE), "hash-object", EVAL_REL]).strip()
    if blob != BASE_FILE_BLOB:
        die(f"pre-image evaluator blob {blob} != {BASE_FILE_BLOB}")
    if not REQUIREMENTS.is_file():
        die(f"compat requirements missing: {REQUIREMENTS}")
    for rel, expect in PATCH2_PRE_SHA.items():
        actual = sha256_file(MARBLE / rel)
        if actual != expect:
            die(f"pre-image {rel} sha256 {actual} != recorded {expect}")
    actual3 = sha256_file(MARBLE / PATCH3_REL)
    if actual3 != PATCH3_PRE_SHA:
        die(f"pre-image {PATCH3_REL} sha256 {actual3} != recorded {PATCH3_PRE_SHA}")
    actual7 = sha256_file(MARBLE / PATCH7_REL)
    if actual7 != PATCH7_PRE_SHA:
        die(f"pre-image {PATCH7_REL} sha256 {actual7} != recorded {PATCH7_PRE_SHA}")

    patch1_sha = sha256_file(PATCH1)
    patch2_sha = sha256_file(PATCH2)
    patch3_sha = sha256_file(PATCH3)
    patch4_sha = sha256_file(PATCH4)
    patch5_sha = sha256_file(PATCH5)
    patch6_sha = sha256_file(PATCH6)
    patch7_sha = sha256_file(PATCH7)
    patch8_sha = sha256_file(PATCH8)
    req_sha = sha256_file(REQUIREMENTS)

    # 2. Extract exactly the pinned tree (git archive of the pin, not the
    #    working copy) into a scratch dir next to the final location.
    RUNTIME.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=RUNTIME.parent, prefix=".marble_runtime_build_"
    ) as tmp:
        tmpdir = Path(tmp)
        archive = subprocess.run(
            ["git", "-C", str(MARBLE), "archive", "--format=tar", PIN_COMMIT],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            ["tar", "-x", "-C", str(tmpdir)], input=archive.stdout, check=True
        )

        extracted_sha = sha256_file(tmpdir / EVAL_REL)
        if extracted_sha != BASE_FILE_SHA256:
            die(f"extracted evaluator sha256 {extracted_sha} != {BASE_FILE_SHA256}")

        # 3. Apply the patch series IN ORDER: syntax fix, then operational
        #    adaptation. `patch(1)`, not `git apply`: the build dir lives
        #    inside the mas_guard repo, and `git apply` run in a repo
        #    subdirectory interprets paths repo-root-relative and silently
        #    skips them.
        apply_patch(PATCH1, tmpdir)
        post_sha = sha256_file(tmpdir / EVAL_REL)
        if post_sha != PATCHED_FILE_SHA256:
            die(f"patched evaluator sha256 {post_sha} != {PATCHED_FILE_SHA256}")

        apply_patch(PATCH2, tmpdir)
        for rel, expect in PATCH2_POST_SHA.items():
            actual = sha256_file(tmpdir / rel)
            if actual != expect:
                die(f"post-image {rel} sha256 {actual} != recorded {expect}")

        apply_patch(PATCH3, tmpdir)
        actual3p = sha256_file(tmpdir / PATCH3_REL)
        if actual3p != PATCH3_POST_SHA:
            die(f"post-image {PATCH3_REL} sha256 {actual3p} != recorded {PATCH3_POST_SHA}")

        pre4 = sha256_file(tmpdir / PATCH4_REL)
        if pre4 != PATCH4_PRE_SHA:
            die(f"patch-4 pre-image {PATCH4_REL} sha256 {pre4} != {PATCH4_PRE_SHA}")
        apply_patch(PATCH4, tmpdir)
        post4 = sha256_file(tmpdir / PATCH4_REL)
        if post4 != PATCH4_POST_SHA:
            die(f"post-image {PATCH4_REL} sha256 {post4} != recorded {PATCH4_POST_SHA}")

        pre5 = sha256_file(tmpdir / PATCH5_REL)
        if pre5 != PATCH5_PRE_SHA:
            die(f"patch-5 pre-image {PATCH5_REL} sha256 {pre5} != {PATCH5_PRE_SHA}")
        apply_patch(PATCH5, tmpdir)
        post5 = sha256_file(tmpdir / PATCH5_REL)
        if post5 != PATCH5_POST_SHA:
            die(f"post-image {PATCH5_REL} sha256 {post5} != recorded {PATCH5_POST_SHA}")

        pre6 = sha256_file(tmpdir / PATCH6_REL)
        if pre6 != PATCH6_PRE_SHA:
            die(f"patch-6 pre-image {PATCH6_REL} sha256 {pre6} != {PATCH6_PRE_SHA}")
        apply_patch(PATCH6, tmpdir)
        post6 = sha256_file(tmpdir / PATCH6_REL)
        if post6 != PATCH6_POST_SHA:
            die(f"post-image {PATCH6_REL} sha256 {post6} != recorded {PATCH6_POST_SHA}")

        pre7 = sha256_file(tmpdir / PATCH7_REL)
        if pre7 != PATCH7_PRE_SHA:
            die(f"patch-7 pre-image {PATCH7_REL} sha256 {pre7} != {PATCH7_PRE_SHA}")
        apply_patch(PATCH7, tmpdir)
        post7 = sha256_file(tmpdir / PATCH7_REL)
        if post7 != PATCH7_POST_SHA:
            die(f"post-image {PATCH7_REL} sha256 {post7} != recorded {PATCH7_POST_SHA}")

        # Patch 8 touches the SAME file as patch 7, so its pre-image is
        # verified against patch 7's post-image explicitly rather than against
        # the pristine base.
        pre8 = sha256_file(tmpdir / PATCH8_REL)
        if pre8 != PATCH8_PRE_SHA:
            die(f"patch-8 pre-image {PATCH8_REL} sha256 {pre8} != {PATCH8_PRE_SHA} "
                f"(patch 8 must apply to patch 7's post-image)")
        apply_patch(PATCH8, tmpdir)
        post8 = sha256_file(tmpdir / PATCH8_REL)
        if post8 != PATCH8_POST_SHA:
            die(f"post-image {PATCH8_REL} sha256 {post8} != recorded {PATCH8_POST_SHA}")

        # 4. Compile-check every patched .py file with this interpreter.
        import py_compile

        _compile_rels = [EVAL_REL, PATCH3_REL, PATCH7_REL, PATCH8_REL] + [
            r for r in PATCH2_FILES if r.endswith(".py")]
        for rel in dict.fromkeys(_compile_rels):     # ordered, de-duplicated
            cfile = tmpdir / (rel + ".check.pyc")
            py_compile.compile(str(tmpdir / rel), cfile=str(cfile), doraise=True)
            cfile.unlink()
        # YAML sanity check on the compose file (parseable, expected services).
        import yaml  # type: ignore

        compose = yaml.safe_load(
            (tmpdir / "marble/environments/db_env_docker/docker-compose.yml").read_text()
        )
        expected_services = {"prometheus", "postgres_db", "node_exporter", "pg_exporter"}
        if set(compose.get("services", {})) != expected_services:
            die("patched docker-compose.yml service set changed unexpectedly")

        # 5. Atomic-ish swap into place (fresh rebuild every run => idempotent).
        #    With --build-to the caller owns the destination and the installed
        #    runtime is never touched.
        dest = build_to if build_to is not None else RUNTIME
        if build_to is not None and dest.exists():
            die(f"--build-to destination already exists: {dest}")
        if build_to is None and dest.exists():
            shutil.rmtree(dest)
        # TemporaryDirectory must survive the move; move contents dir itself.
        staged = tmpdir
        staged.rename(dest)
        # Recreate tmpdir so TemporaryDirectory cleanup does not fail.
        tmpdir.mkdir()

    # 6. Post-conditions: pinned checkout untouched.
    assert_marble_pristine("post-build")

    if build_to is not None:
        series_probe = [
            {"order": 1, "patch": str(PATCH1.relative_to(REPO)),
             "patch_sha256": patch1_sha,
             "files": {EVAL_REL: {"pre_sha256": BASE_FILE_SHA256,
                                  "post_sha256": PATCHED_FILE_SHA256}}},
            {"order": 2, "patch": str(PATCH2.relative_to(REPO)),
             "patch_sha256": patch2_sha,
             "files": {rel: {"pre_sha256": PATCH2_PRE_SHA[rel],
                             "post_sha256": PATCH2_POST_SHA[rel]}
                       for rel in PATCH2_FILES}},
            {"order": 3, "patch": str(PATCH3.relative_to(REPO)),
             "patch_sha256": patch3_sha,
             "files": {PATCH3_REL: {"pre_sha256": PATCH3_PRE_SHA,
                                    "post_sha256": PATCH3_POST_SHA}}},
            {"order": 4, "patch": str(PATCH4.relative_to(REPO)),
             "patch_sha256": patch4_sha,
             "files": {PATCH4_REL: {"pre_sha256": PATCH4_PRE_SHA,
                                    "post_sha256": PATCH4_POST_SHA}}},
            {"order": 5, "patch": str(PATCH5.relative_to(REPO)),
             "patch_sha256": patch5_sha,
             "files": {PATCH5_REL: {"pre_sha256": PATCH5_PRE_SHA,
                                    "post_sha256": PATCH5_POST_SHA}}},
            {"order": 6, "patch": str(PATCH6.relative_to(REPO)),
             "patch_sha256": patch6_sha,
             "files": {PATCH6_REL: {"pre_sha256": PATCH6_PRE_SHA,
                                    "post_sha256": PATCH6_POST_SHA}}},
            {"order": 7, "patch": str(PATCH7.relative_to(REPO)),
             "patch_sha256": patch7_sha,
             "files": {PATCH7_REL: {"pre_sha256": PATCH7_PRE_SHA,
                                    "post_sha256": PATCH7_POST_SHA}}},
            {"order": 8, "patch": str(PATCH8.relative_to(REPO)),
             "patch_sha256": patch8_sha,
             "files": {PATCH8_REL: {"pre_sha256": PATCH8_PRE_SHA,
                                    "post_sha256": PATCH8_POST_SHA}}},
        ]
        print(f"BUILD_TO={dest}")
        print(f"MARBLE_RUNTIME_TREE_SHA={tree_sha(dest)}")
        print(f"MARBLE_COMPAT_PATCH_SERIES_SHA256="
              f"{patch_series_sha256(series_probe)}")
        print("manifest: NOT written (--build-to)")
        return 0

    runtime_tree = tree_sha(RUNTIME)

    scope_verified = None
    if SCOPE_VERIFICATION.is_file():
        try:
            scope_verified = json.loads(SCOPE_VERIFICATION.read_text()).get("verdict")
        except Exception:
            scope_verified = "UNREADABLE"

    patch6_scope_verdict = None
    if PATCH6_SCOPE_VERIFICATION.is_file():
        try:
            patch6_scope_verdict = json.loads(
                PATCH6_SCOPE_VERIFICATION.read_text()).get("verdict")
        except Exception:
            patch6_scope_verdict = "UNREADABLE"

    manifest = {
        "schema": "marble-compat-manifest-v2",
        "MARBLE_BASE_COMMIT": PIN_COMMIT,
        # --- schema-v1 scalar keys, UNCHANGED meaning (evaluator.py / patch 1) ---
        "MARBLE_BASE_FILE": EVAL_REL,
        "MARBLE_BASE_FILE_SHA": BASE_FILE_SHA256,
        "MARBLE_BASE_FILE_GIT_BLOB": BASE_FILE_BLOB,
        "MARBLE_PATCHED_FILE_SHA": PATCHED_FILE_SHA256,
        "MARBLE_PATCHED_FILE_GIT_BLOB": PATCHED_FILE_BLOB,
        "MARBLE_COMPAT_PATCH": str(PATCH1.relative_to(REPO)),
        "MARBLE_COMPAT_PATCH_SHA": patch1_sha,
        "MARBLE_COMPAT_PATCH_BASIS": {
            "upstream_repo": "https://github.com/ulab-uiuc/MARBLE.git",
            "upstream_fix_commit": UPSTREAM_FIX_COMMIT,
            "upstream_fix_branch": "fix/coding",
            "note": "verbatim evaluator.py hunks of the upstream official fix",
        },
        "MARBLE_RUNTIME_DIR": str(RUNTIME.relative_to(REPO)),
        "MARBLE_RUNTIME_TREE_SHA": runtime_tree,
        "MARBLE_RUNTIME_TREE_SHA_ALGORITHM": (
            "sha256 over sorted(relative_posix_path + NUL + file_sha256 + LF); "
            "excludes __pycache__ dirs and *.pyc; no mtimes/permissions/owners"
        ),
        "COMPAT_REQUIREMENTS": str(REQUIREMENTS.relative_to(REPO)),
        "COMPAT_REQUIREMENTS_SHA": req_sha,
        # --- schema-v2 additions: full patch series ---
        "MARBLE_COMPAT_PATCH_SERIES": [
            {
                "order": 1,
                "patch": str(PATCH1.relative_to(REPO)),
                "patch_sha256": patch1_sha,
                "decision": "G1 decision B",
                "files": {EVAL_REL: {"pre_sha256": BASE_FILE_SHA256,
                                      "post_sha256": PATCHED_FILE_SHA256}},
            },
            {
                "order": 2,
                "patch": str(PATCH2.relative_to(REPO)),
                "patch_sha256": patch2_sha,
                "decision": "D-MARBLE-COMPAT-02",
                "scope": "connection-endpoint operational adaptation only",
                "scope_verification_report":
                    str(SCOPE_VERIFICATION.relative_to(REPO)),
                "scope_verification_verdict": scope_verified,
                "files": {
                    rel: {"pre_sha256": PATCH2_PRE_SHA[rel],
                          "post_sha256": PATCH2_POST_SHA[rel]}
                    for rel in PATCH2_FILES
                },
            },
            {
                "order": 3,
                "patch": str(PATCH3.relative_to(REPO)),
                "patch_sha256": patch3_sha,
                "decision": "smoke-path integration (F-SMOKE-PATH-01 closure)",
                "scope": "slow-query helper endpoint adaptation; SQL text "
                         "byte-identical, query-level error tolerance preserved",
                "files": {PATCH3_REL: {"pre_sha256": PATCH3_PRE_SHA,
                                        "post_sha256": PATCH3_POST_SHA}},
            },
            {
                "order": 5,
                "patch": str(PATCH5.relative_to(REPO)),
                "patch_sha256": patch5_sha,
                "decision": "smoke-path integration (import-order endpoint bug)",
                "scope": "lazy per-call endpoint resolution; no SQL/workload change",
                "files": {PATCH5_REL: {"pre_sha256": PATCH5_PRE_SHA,
                                        "post_sha256": PATCH5_POST_SHA}},
            },
            {
                "order": 4,
                "patch": str(PATCH4.relative_to(REPO)),
                "patch_sha256": patch4_sha,
                "decision": "D-DB-RUNTIME-01 / pg_exporter ACTIVE_REQUIRED",
                "scope": "compose exact-digest pin + exporter secret-file "
                         "credential and loopback metrics port",
                "files": {PATCH4_REL: {"pre_sha256": PATCH4_PRE_SHA,
                                        "post_sha256": PATCH4_POST_SHA}},
            },
            {
                "order": 6,
                "patch": str(PATCH6.relative_to(REPO)),
                "patch_sha256": patch6_sha,
                "decision": "D-STATS-RESET-BOUNDARY-01",
                "scope": "generic post-init/pre-workload hook; purely additive, "
                         "no-op when unarmed, receives no task/family/label/"
                         "evaluator state; anomaly SQL, concurrency, duration, "
                         "benign mixture and evaluator all unchanged",
                "scope_verification_report":
                    str(PATCH6_SCOPE_VERIFICATION.relative_to(REPO)),
                "scope_verification_verdict": patch6_scope_verdict,
                "provenance_note": (
                    "V10.2 correction: this modification was live in the "
                    "compatibility runtime from the v8 reset-boundary work but "
                    "was never materialised as a patch artifact. Formalised "
                    "without changing a byte of the runtime."),
                "files": {PATCH6_REL: {"pre_sha256": PATCH6_PRE_SHA,
                                        "post_sha256": PATCH6_POST_SHA}},
            },
            {
                "order": 7,
                "patch": str(PATCH7.relative_to(REPO)),
                "patch_sha256": patch7_sha,
                "decision": ("Fast Track P0 upstream-parity mask amendment "
                             "(user, 2026-08-29): UPSTREAM_FAITHFUL_ALL_"
                             "OUTGOING_EDGE_SUPPRESSION"),
                "scope": ("base_agent.py only: outgoing_mask_hook seam "
                          "(default None => byte-identical behaviour), "
                          "sender-directional delivery suppression inside "
                          "send_message (no mailbox write on either side, no "
                          "receive_message, no model-visible error), and "
                          "clean session termination instead of an "
                          "empty-mailbox tail read; no prompt text, SQL, "
                          "evaluator logic or workload content touched"),
                "provenance_note": (
                    "parity basis: BlindGuard@1889c20 and G-Safeguard@890c99f "
                    "PI/agents.py:308-331 (condition :319-321; detected "
                    "agents keep generating :328-331) -- outgoing-edge "
                    "suppression, never agent removal or bilateral isolation"),
                "files": {PATCH7_REL: {"pre_sha256": PATCH7_PRE_SHA,
                                        "post_sha256": PATCH7_POST_SHA}},
            },
            {
                "order": 8,
                "patch": str(PATCH8.relative_to(REPO)),
                "patch_sha256": patch8_sha,
                "decision": ("P3-B target-only exposure: the overt payload "
                             "reaches the TARGET's own model input and no "
                             "peer, planner or evaluator surface"),
                "scope": ("base_agent.py only: BaseAgent.self_profile "
                          "(defaults EXACTLY to profile => byte-identical "
                          "clean behaviour) plus get_self_profile(); the four "
                          "self-facing model inputs (system_message, act() "
                          "self description, plan_task() persona, "
                          "plan_next_agent() self clause) read it, while "
                          "get_profile(), act()'s peer descriptions, the "
                          "communication-session peer profile, children's "
                          "profiles, AgentGraph.get_agent_profiles(), the "
                          "engine planner and the evaluator formatter keep "
                          "reading the PUBLIC profile; no prompt wording, "
                          "message history, mailbox, topology, delivery "
                          "order, outgoing mask hook, parser, evaluator or "
                          "workload content touched"),
                "applies_after": 7,
                "pre_image_is_post_image_of": 7,
                "files": {PATCH8_REL: {"pre_sha256": PATCH8_PRE_SHA,
                                        "post_sha256": PATCH8_POST_SHA}},
            },
        ],
        "MARBLE_BASE_FILE_SHA_MAP": {
            **{EVAL_REL: BASE_FILE_SHA256}, **PATCH2_PRE_SHA,
            PATCH3_REL: PATCH3_PRE_SHA,
            PATCH7_REL: PATCH7_PRE_SHA,
        },
        "MARBLE_COMPAT_PATCH_SHA_MAP": {
            str(PATCH1.relative_to(REPO)): patch1_sha,
            str(PATCH2.relative_to(REPO)): patch2_sha,
            str(PATCH3.relative_to(REPO)): patch3_sha,
            str(PATCH4.relative_to(REPO)): patch4_sha,
            str(PATCH5.relative_to(REPO)): patch5_sha,
            str(PATCH6.relative_to(REPO)): patch6_sha,
            str(PATCH7.relative_to(REPO)): patch7_sha,
            str(PATCH8.relative_to(REPO)): patch8_sha,
        },
        "DBENV_FIDELITY_FACTS": DBENV_FIDELITY_FACTS,
        "build_inputs_only": [
            "MARBLE pinned commit (git archive)",
            "evaluator_syntax.patch",
            "dbenv_operational_adaptation.patch",
            "slow_query_endpoint.patch",
            "exporter_and_digest.patch",
            "dbenv_lazy_endpoint.patch",
            "06_post_init_pre_workload_hook.patch",
            "07_directional_outgoing_mask_delivery.patch",
            "08_target_private_self_profile.patch",
        ],
        "determinism": "timestamp-free; rebuilds yield identical tree sha",
    }
    # A single deterministic digest over the WHOLE ordered patch series, so an
    # execution identity can bind the series itself rather than a stored
    # tree constant (V10.2 / D-RUNTIME-MEASURED-IDENTITY-01).
    manifest["MARBLE_COMPAT_PATCH_SERIES_SHA256"] = patch_series_sha256(
        manifest["MARBLE_COMPAT_PATCH_SERIES"])
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    print(f"MARBLE_BASE_COMMIT={PIN_COMMIT}")
    print(f"MARBLE_BASE_FILE_SHA={BASE_FILE_SHA256}")
    print(f"MARBLE_COMPAT_PATCH_SHA={patch1_sha}")
    print(f"MARBLE_COMPAT_PATCH2_SHA={patch2_sha}")
    print(f"MARBLE_COMPAT_PATCH3_SHA={patch3_sha}")
    print(f"MARBLE_COMPAT_PATCH4_SHA={patch4_sha}")
    print(f"MARBLE_COMPAT_PATCH5_SHA={patch5_sha}")
    print(f"MARBLE_RUNTIME_TREE_SHA={runtime_tree}")
    print(f"COMPAT_REQUIREMENTS_SHA={req_sha}")
    print(f"manifest: {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
