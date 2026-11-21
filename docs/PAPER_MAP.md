# Paper map

Where each part of the paper is implemented. Equation and section numbers follow the submitted manuscript; every path is relative to the repository root.

## Section 3, Eq. (1): contextual similarity and the fixed-count alert (BlindGuard)

- `src/mhguard/view_v2/models_v2.py` — BlindGuardPatchedPort.forward: the hierarchical encoder of the released code; `blind_native_corruption`: its directional noise
- `src/mhguard/view_v2/scoring.py` — score_bg: the contextual similarity score of Eq. (1)
- `scripts/p8/p8_component_cube_eval.py` — paper_auc: the top-3 AUC of the fixed-count alert (K = 3)

## Section 4.2, Eqs. (2)-(3): edge features and role-pair modulation (FiLM)

- `src/mhguard/p8j1/model.py` — MHGuardP8J1: the agent encoder (per-edge means of the message embeddings, FiLM by the sender's and recipient's roles, the four views)
- `src/mhguard/view_v2/models_v2.py` — RelationFiLM: the scale and shift computed from the two role embeddings
- `src/mhguard/p8j1/cells.py` — CellConfig: the encoder options of the selected configuration (relation mode, fusion, residual input)

## Section 4.2, Eq. (4): four views and the residual connection

- `src/mhguard/p8j1/model.py` — MHGuardP8J1.forward: z = normalize(u_hist + psi_theta(F)) when residual_input = HISTORY_MEAN; the last layer of psi_theta starts at zero
- `src/mhguard/p8j1/cells.py` — RESIDUAL_MODES

## Section 4.3, Eq. (5): other-role mixing

- `src/mhguard/p8j1/corruption.py` — corrupt_view (recipe MIX): the corrupted copy of a message as the normalized mixture with a donor message of another role; `_donor`, `_donor_any`: donor selection
- `src/mhguard/p8j1/sampler.py` — donor pools over the training set

## Section 4.3, Eq. (6): supervised contrastive training

- `src/mhguard/p8j1/losses.py` — p8j1_loss: the supervised contrastive loss with the role as the class and the corrupted copies as negatives only

## Section 4.3, Eq. (7): role-pattern scorer

- `src/mhguard/p8j1/scorers.py` — NormalScorer (ROLE_MEAN_SHARED_SHRINKAGE_COVARIANCE): role means, the shared Ledoit-Wolf covariance and the Mahalanobis score divided by the dimension
- `src/mhguard/p8j1/driver.py` — reference_rows: the representations of the normal training episodes that form the role patterns

## Section 4.4, Eq. (8): clean-calibrated alert

- `src/mhguard/conformal.py` — conformal_pvalue, role_conditioned_pvalues, conformal_flags: the conformal p-value against the calibration scores of the agent's role and the alert at alpha
- `src/mhguard/p8j1/calibration.py` — the calibration pool and folds
- `scripts/p8/p8_metric_pairing_eval.py` — evaluation under the clean-calibrated alert (true-positive rates, J, realized false-alarm rate)
- `scripts/p8/intervention_flags.py` — the alerts of the frozen fit that the relaunch study uses

## Section 4.5: detect-then-relaunch remediation

- `src/phase2/efd_v2/p13_relaunch_design.py` — flagged_set: the agents flagged at any round of the recorded episode; random_replacement_set: the matched-count random control; generate: the relaunch design
- `scripts/phase2/run_p13_relaunch_collection.py` — runs the relaunched episodes
- `scripts/p8/p13_relaunch_asr.py` — attack success rate and harm removed per attack and pooled

## Algorithm 1: training, role patterns, calibration, inference

- `src/mhguard/p8j1/driver.py` — FitJob, build_model, fit_candidate: the training loop (epochs, batches, corruption, loss, early stopping on the validation objective)
- `src/mhguard/p8j1/seeds.py` — derive_seed, seed_bundle: the seeds of every fit (Appendix D, Seeds)
- `src/mhguard/p8j1/selector.py` — J, eligible, rank: the selection rule of the hyperparameter search (Appendix D, Hyperparameter selection)
- `scripts/p8/run_p8_stage.py` — the staged search; `scripts/p8/p8_component_cube_train.py`, `p8_component_cube_eval.py`: the component study and the final fits

## Section 5.1 and Appendices A-B: the role-specialized MAS and the four attacks

- `configs/phase2/p4/P4_COLLECTION_DESIGN_V1.json` — the collection design: tasks, blocks, roles, graphs, attack registry and injected texts
- `configs/phase2/p12_dtest/` — the test-set designs; `configs/phase2/p13_relaunch/`: the relaunch designs
- `src/phase2/efd_v2/` — the engine bindings (P4 design and attack registry, P11, P12, P13)
- `data/sample_block/` — one validation block in the canonical format (Appendix A, Data availability)

## Appendix E: the adapter

- `src/mhguard/data_pipeline/schema_v3.py` — CanonicalDeliveryRecord: the common format (author, recipient, roles, position, text)
- `scripts/p5p7/build_canonical_dataset.py` — canonical tables; `encode_canonical_sources.py`: one MiniLM embedding per message; `build_feature_dataset.py`: feature views
- `src/mhguard/view_v2/view_builder.py` — AgentRoundGraphViewV2, AgentRoundGraphViewBuilderV2: the per-round interaction-graph view
- `src/mhguard/view_v2/models_v2.py` — gs_adapt_fit, gs_adapt_score: the inputs of G-Safeguard; `scoring.py: score_bg, score_gs`: the inputs and scores of the two ports
- `scripts/phase2/bg_suite_generate.py` — regeneration of BlindGuard's six attacks; `experiments/baseline_repro/`: the PI-MMLU graphs with one to four malicious agents

## Appendix D: metrics and baselines

- `src/mhguard/p8j1/selector.py` — J: 0.75 x mean + 0.25 x min of the four true-positive rates
- `scripts/p8/visibility_ladder.py` — top3_auc and the linear probe (logistic regression, out of fold by task)
- `src/mhguard/view_v2/models_v2.py` — BlindGuardPatchedPort, GSafeguardPaperPort, gs_loss: the two ports; `src/mhguard/p8j1/gs_fit.py`: the G-Safeguard fit
- `docs/baselines/BLINDGUARD_CORRECTION.md` — what improved BlindGuard changes in the released code
- `scripts/p8/paper_numbers_handoff.py` — the numbers of the tables from the evaluator outputs

## Appendix F: additional results

- `reference_results/results/phase2/` — the evaluator summaries behind every table
- `reference_results/significance_tests_20261121/` — the paired significance tests (Appendix F, Significance of the differences)
