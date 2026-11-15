# Setup

Two Python environments, three pinned upstream checkouts, Docker for the database environment, one sentence-embedding model.

## 1. Pinned upstream checkouts (repository root, git-ignored)

```bash
git clone https://github.com/ulab-uiuc/MARBLE.git && git -C MARBLE checkout 8d60fa17b5596b44458a52d4296061b9fc13d6f2
git clone https://github.com/MR9812/BlindGuard.git && git -C BlindGuard checkout 1889c20a326ba9ba9a6982744d473626e74f9986
git clone https://github.com/wslong20/G-safeguard.git && git -C G-safeguard checkout 890c99f1cbc864e9ff0c85859619a14f42bc9cab
# BlindGuard: apply the three correction patches (docs/BASELINES.md); pre/post digests in patches/blindguard/1889c20/PATCH_SERIES.json
for p in patches/blindguard/1889c20/0*.patch; do git -C BlindGuard apply ../"$p"; done
```
`MARBLE/` stays pristine: the engine never runs from it. The runtime it runs from is built from it (section 4).

## 2. Engine environment (data collection)

Python 3.10. Install MARBLE in editable mode and the locked packages:
```bash
python3.10 -m venv .venv-engine && . .venv-engine/bin/activate
pip install -e ./MARBLE && pip install -r environment/engine-requirements.lock
```
Point `MHGUARD_ENGINE_PYTHON` at this interpreter (`.env.example`). The collection runners insert the patched runtime clone at the
front of `sys.path` themselves, so the editable MARBLE is never imported for an episode.

## 3. Detector environment (features, training, evaluation)

Python 3.10.20 with CUDA 12.4: `environment/detector-requirements.lock` is the exact freeze we used (PyTorch 2.5.1+cu124,
torch-geometric 2.8.0, torch-scatter 2.1.2, sentence-transformers 5.6.0, scikit-learn 1.7.2, numpy 2.2.6; the CUDA wheels come from
the PyTorch and PyG indices). One NVIDIA RTX 4090 (24 GB) ran every fit of the paper. Download
`sentence-transformers/all-MiniLM-L6-v2` once; the scripts run with `HF_HUB_OFFLINE=1`. Run the shell pipelines with this
environment activated (`MHGUARD_DETECTOR_PYTHON` may name it for the engine's runtime spec).

## 4. Runtime clones (engine), built from the pin and the patch series

```bash
python scripts/phase2/build_marble_runtime.py            # MARBLE 8d60fa17 + patches/marble/8d60fa17 (8 patches) -> .research/local/marble_runtime
python scripts/phase2/build_efd_v2_runtime.py            # + patches/marble_runtime/10 (communication package, engine/agent edits) -> marble_runtime_efd_v2
python scripts/phase2/build_dbconsult_runtime.py         # + patches/marble_runtime/11 (DB-consultation hooks)                     -> marble_runtime_efd_dbconsult_v1
python scripts/phase2/build_efd_evidence_runtime.py      # evidence-v2 patches A1/A2/C3                                          -> marble_runtime_efd_evidence_v1
python scripts/phase2/build_efd_ev2_routing_runtime.py   # routing amendments                                                     -> marble_runtime_efd_evidence_routing_v1
python scripts/phase2/build_efd_ev2_routing_desc1_runtime.py   # compact descriptions, section memory (configured peer order)   -> ..._desc1_v1
python scripts/phase2/build_efd_ev2_routing_desc1_runtime.py --peer-order CONTACT_PEER_ORDER_RANDOM_PER_DECISION_V1   # r3: random peer order -> ..._desc1_randorder_v1 (the clone the P4/P11/P12/P13 runners use)
```
Run the builders with the engine interpreter (they import PyYAML) and `MHGUARD_REPO_ROOT` set to the repository root. The build records
(`RUNTIME_BUILD_RECORD.json` in each clone) hold repository-relative paths, so their digests are the same on every machine; the pilot designs under
`.research/local/context/P4_P11_SPLIT_V4_SUCCESSOR_DRAFT_V1/` are digest-bound to them and validate after the rebuild. Every builder checks the pre-image digests it expects and refuses otherwise. The last clone's code digest must equal
`runtime_revision.runtime_code_sha256` of `configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json`; the design loader checks this before
any run. Parallel streams use per-slot copies of the last clone (`scripts/phase2/run_parallel_collection.py`).

## 5. Database environment

Docker Engine with Compose v2, usable without `sudo`. Images and digests: `environment/docker-images.md`. Create the password file
`.research/local/.marble_dbenv_pg_pass` (any value; never committed). Each parallel slot binds its own loopback ports.

## 6. Credentials and budget declarations

Copy `.env.example` to `.env` and set `OPENAI_API_KEY` (the name is taken from `configs/phase2/model_profiles_successor.yaml`;
default endpoint OpenAI chat completions, model snapshot `gpt-4o-mini-2024-07-18`). The engine never reads the key outside the
transport, never logs it, and refuses to run a paid stage without an APPROVED stream approval: a JSON that binds the design, the
guidance, the runtime digest, the ordered unit list and a hard cost ceiling. The planners write these files from your own
`--approval-text`, `--approved-by` and `--ceiling-usd-total` (they are budget declarations, not permissions granted by anyone else),
and `MHGUARD_EFD_V2_LIVE=1` must be set in the process that spends.

## 7. Verification (no provider call)

```bash
python scripts/phase2/run_p4_collection.py --plan            # static check of the 1,900 units against the resolver and the registry (blocks_all_pass: true)
python scripts/phase2/run_p11_rcv2_collection.py --plan      # same for the 120 role-confusion v2 units
python scripts/phase2/run_efd_ev2_routing_desc1_experiment.py --dump-units --revision r3   # the pilot design the engine binds to validates
pytest tests -q                                             # detector and engine unit tests (synthetic fixtures; BlindGuard/G-safeguard cloned)
```
`--dry-run` of a collection runner executes one unit against a real database environment with a scripted model double (Docker, no provider);
`--live` needs the approval file and `MHGUARD_EFD_V2_LIVE=1`.
