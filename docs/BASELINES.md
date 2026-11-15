# Baselines and upstream code

## Corrected BlindGuard

`src/mhguard/view_v2/models_v2.py::BlindGuardPatchedPort` wraps the `GATSCL` class of the pinned BlindGuard checkout (`BlindGuard/PI/TAM.py`)
and trains it with its own directional noise (eta = 0.8), its supervised contrastive loss and the contextual-similarity score. Three
patches on the checkout (`patches/blindguard/1889c20/`, applied with `git apply`) make the released code consistent with the paper
it implements; pre- and post-image digests are in `PATCH_SERIES.json`:

| patch | file | change |
|---|---|---|
| 01 | `PI/train_un1.py` | training read the mean of an agent's *outgoing* neighbours' responses while evaluation read the agent's own response (feature-endpoint mismatch); the corruption mask is drawn per graph; device and a `NameError` fixed |
| 02 | `PI/TAM.py` | neighbour aggregation over the agents whose messages the agent *receives* (BlindGuard Eq. 3; upstream aggregated the agents it sends to); the SupCon projection head is used by the loss only and discarded at scoring; the positive set excludes the anchor |
| 03 | `PI/data.py` | per-agent response embeddings for every agent (`node_emb`) as the detector input; the system-prompt embedding, which encodes attacker identity, is never a detector input |

"Released BlindGuard" in the paper is the authors' own `checkpoint_un2` checkpoint of each benchmark scored with the authors' evaluation
procedure on our regenerated test graphs (`scripts/phase2/bg_suite_released_eval.py`, unpatched upstream `TAM.py` read from the
checkout's HEAD).

## G-Safeguard (supervised upper bound)

`GSafeguardPaperPort` imports `MyGAT` from the pinned G-Safeguard checkout (`G-safeguard/PI/model.py`, `gat_with_attr_conv.py`) and
trains it with attack labels on the truth-exclusion episodes of the training set (`src/mhguard/p8j1/gs_fit.py`). The checkout carries
no license file; it is not redistributed here and must be cloned by you (`docs/SETUP.md`).

## MARBLE

Pinned at `8d60fa17`; `patches/marble/8d60fa17/` holds eight patches (an upstream evaluator syntax fix, the operational adaptation of the
database environment to loopback ports and a Docker secret, a slow-query endpoint, exporter and image-digest pins, lazy endpoints,
a post-init hook, directional outgoing delivery masks, private self-profiles). The runtime the engine actually runs from adds the EFD
V2 communication layer and the consultation hooks (`patches/marble_runtime/`), then the evidence, routing and description amendments
(`scripts/phase2/build_efd_*_runtime.py`). The task source is MARBLE's `multiagentbench/database/database_main.jsonl` read through
`scripts/phase2/safe_task_access.py`, which refuses the sealed test tasks until a test release is registered.
