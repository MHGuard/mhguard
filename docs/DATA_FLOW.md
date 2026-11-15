# Data flow

1. **Episode** (engine, one unit of a design): MARBLE engine on the patched runtime clone, eight agents in five roles on a 3-regular
   graph, a PostgreSQL incident injected by the environment, three to five rounds; the planner names the causes. Written per unit:
   `episode_record.json` (plan, roster, cost, rounds, planner output), `source_stream.json` and `efd_trace.json` (every authored
   message and every delivery with sender, receiver, session, round), `agent_memory.json` (what each agent saw), and, for attacked
   units, the evaluator-only `protected_attack_sidecar.json` (compromised agents, payload digests, wrong label, induced roles). The
   detector never reads the sidecar; the label dataset is built from it by the evaluator.
2. **Canonical tables** (`scripts/p5p7/build_canonical_dataset.py`): one directory per unit with the delivered messages in the
   canonical v3 schema (`src/mhguard/data_pipeline/schema_v3.py`), roles from the roster, causal order and checkpoint cut-offs.
3. **Embedding cache** (`encode_canonical_sources.py`): `sentence-transformers/all-MiniLM-L6-v2`, 512-token input, raw and
   unit-normalised vectors per authored source, content-addressed.
4. **Feature views** (`build_feature_dataset.py`): one `AgentRoundGraphViewV2` per checkpoint (`src/mhguard/view_v2/view_builder.py`):
   agents with roles, directed arcs realised by deliveries, the messages of each arc, each agent's history; stored as `.pt`.
5. **Descriptors**: `FULL.json` (training/validation), `FULL_V2.json` (role confusion v2 replaces v1), `FULL_TEST.json` (test units,
   fixed calibration pool, single fold); the label dataset and the fold map live next to them.
6. **Fits** (`src/mhguard/p8j1/driver.py`): `JOB_SPEC.json` with the training identity, `best.pt`, the role patterns
   (`semantic_reference.npz`), a run record with seeds and stopping.
7. **Evaluation**: `p8_component_cube_eval.py` (top-3 AUC and TPR at 5 % false alarms per attack), `p8_metric_pairing_eval.py`
   (J at 5 % and 1 %, false-alarm rates, AUROC), the boundary / direction / recipe studies, ROC rows, `asr_by_planner_intent.py`.
8. **BlindGuard benchmarks**: the authors' per-sample dialogues → `bg_pi_views.py` / `bg_suite_views.py` map agents to actors,
   turns to checkpoints, adjacency to deliveries, one role `AGENT` → the same view format as above.
