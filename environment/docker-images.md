# Container images of the database environment

The role-specialized MAS runs MARBLE's PostgreSQL incident environment under Docker Compose (the compose file lives inside the
patched runtime clone, `.research/local/marble_runtime*/marble/environments/db_env_docker/docker-compose.yml`, built by
`scripts/phase2/build_marble_runtime.py`).

| service | image | pin |
|---|---|---|
| postgres_db | `postgres@sha256:74e110c41804365e3915fcc09d5e7a1eff50161aaa94d5da0e58e0cd75ae509c` (PostgreSQL 15) | exact digest in the compose file (`MARBLE_DBENV_PG_IMAGE`) |
| prometheus, node_exporter, postgres_exporter | `prom/prometheus`, `prom/node-exporter`, `wrouesnel/postgres_exporter` | exact digests in `configs/phase2/compose/image_digest_pin_override.yml` (pass with a second `-f`) |

Requirements: Docker Engine with the Compose v2 plugin, usable without `sudo` by the user running the collection; loopback-only
host ports (PostgreSQL base port 26052, Prometheus 9371, exporter 9471 per parallel slot, see `src/phase2/efd_v2/desc1_revisions.py`);
the database password is read from a file (`.research/local/.marble_dbenv_pg_pass`, created by you, never committed).
