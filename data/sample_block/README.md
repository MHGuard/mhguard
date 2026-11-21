# Dataset sample: one validation block (task 61, block 1)

Five episodes of the role-specialized MAS in the canonical (adapter) format that every detector reads: the normal episode
(`P4_D_dev__task61_b01__CLEAN`) and the four attacked episodes of the same block, truth exclusion (`TCTE`), selective distortion
(`SID`), collusion (`DLC`) and role confusion (`P11_D_dev__task61_b01__RCV2`). The block fixes the roster (`actor_roster.json`),
the role assignment, the graph (`graphs.json`) and the schedule; the attacked episodes share the same three malicious agents
(`labels.json`, `direct_label_by_actor`).

Per episode: `source_utterances.json` (every message with author, recipient, round and text), `delivery_events.json`
(the directed deliveries that form the edges), `session_turns.json` and `communication_sessions.json` (the conversations),
`checkpoint_boundaries.json` and `checkpoint_snapshot_index.json` (the round ends at which the detectors score),
`directed_arc_source_index.json`, `observation_gaps.json`, `episode_lineage.json` (provenance; the absolute path of the
research machine is replaced by `<research-root>`), `COMMIT_RECEIPT.json` (digests of the canonical build).

The full dataset (1,900 training, validation and calibration episodes and 600 test episodes) is available to the reviewers and,
on request, to researchers; `docs/REPRODUCE.md` gives the cost of regenerating it with the engine of this repository. The 100 task
definitions are in `configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json` (`task_bindings`).
