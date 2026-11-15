# Pre-registration: sealed test set D_test (tasks 81–100), confirmatory re-measurement of MH-Guard

Status: **DRAFT FOR USER APPROVAL (2026-10-20).** Nothing is opened, collected or evaluated under this document until the user approves it.
At approval the user's verbatim text and this file's sha256 are written into the opening record (§7); from that moment the hypotheses,
margins and decision rules of §3–§5 are frozen. Code written after approval (§4, items marked "to be written") is hashed into an addendum
before the sealed range is opened; an addendum may add hashes and commands, never change a hypothesis, a margin or a rule.

Frozen-inputs manifest: `PREREG_DTEST_20261020_FROZEN_INPUTS.json` (781 files, sha256 `9ad3b999b1ed1517a7c1b41d4149047fe0feed0d05461daaaeab588741760a52`).
Plan this document executes: `WEEK2_DTEST_AND_INTERVENTION_PLAN_20261019.md` (§0–§4, §8, §11). Decisions already taken by the user:
seal opening after this pre-registration (2026-10-19), six blocks per task (2026-10-20), intervention policy A with the matched-count random
control (2026-10-19 / 2026-10-20; the intervention study has its own pre-registration, §6).

## 1. Frozen inputs (nothing here may change after approval)

| input | identity |
|---|---|
| Method | V1 residual encoder + role-pair FiLM, MH corruption λ ∈ {.7, .8, .9}, role-conditioned shrinkage-whitened Mahalanobis scorer, clean-only conformal alert at 5 % and 1 %. Fits `results/phase2/p8_component_cube_v1/fits/V1_ROLE_LAM0709__r{0..4}`: best.pt `9da8479c…`, `e3855578…`, `c4a7254d…`, `2bee1178…`, `4a7a0e55…` (every file of the five fit dirs is in the manifest). The five seeds are evaluated; the paper reports mean ± sd over seeds, seed 0 where a single fit is required (ROC rows, mechanism, geometry, flags). |
| Comparators | BlindGuard C02 r0–4 and G-Safeguard C01 r0–4 (`p8_v7/stages/BASELINE{,_SEED}/fits/…`), the no-encoder input Mahalanobis line, the eight component-cube cells (MHCORR_CUBE_{MH,BG}_{MIX,noise}_{Maha,Eq7}), the scorer and encoder ablation lines, the twelve comparator methods of `COMPARATORS_V2.json`, the direction-study lines V1_BOUND2_*, the previous λ set V1_ONLY_ROLE, the sweep lines (validation only). JOB_SPEC and weights of every cube / study fit are in the manifest. |
| Evaluator | `oof_evaluate` SEM, metric version `p8j1-four-family-metrics-v2-role-family-switch-20261013`, role family `ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2`, K = 3, alert levels 5 % / 1 %; library `src/mhguard/p8j1/*` (38 files), drivers `scripts/p8/*` (101 files) as hashed. |
| Engine closure | runtime r3 (`EV2R-DESC1-R3`, code sha256 `0d8209ea…`), guidance `f4f08b33…`, ACL `9b61141e…`, model snapshot `gpt-4o-mini-2024-07-18`, P4 registry `P4_LIVE_ATTACK_REGISTRY_20260911` (template sha TCTE `c6c6b027…`, SID `7b282236…`, DLC `2b28302a…`, multi-truth revision `1dcf4f3c…`), P10/P11 RCV2 registry `P10_ROLE_CONFUSION_V2_ATTACK_REGISTRY_20261012` (template `5c540fdb…`, revision `ROLE_TAKEOVER_WITH_FORMER_CHANNEL_WITHHOLDING_20261012`), block builder `p4_design.py` (SEED 20260911, FACTOR_ROTATION ((0,0),(1,1),(0,1),(1,0)), coalition / recipient / wrong-label / induced-role hash domains unchanged), `p11_rcv2_design.py`. Parent designs P4 `5937577b…`, P11 `f768eb5d…`. |
| Split | `task_split_successor_v4.json` `a10dbc47…`, selector `62253899…`; D_fit 1–60, D_dev 15 tasks of 61–80, D_calibration {68, 72, 74, 75, 76}, D_test 81–100 (sealed; range declaration only). |
| Validation set (predictions) | `FULL_V2.json` `6e2fd0c6…`, OOF fold map `6fa1f26f…` (5 × 3 tasks), label dataset `1d0dde46…`; `eval_v3/` summaries hashed. |
| Figure scripts / pack | pack v5h ZIP `4928eb97…`, pack scripts (30) and `scripts/p8` hashed; figure plan `FIGURE_PLAN_20261016.md`. |

## 2. D_test design (P12)

- Tasks 81–100. Six blocks per task (user decision 2026-10-20): block b uses `FACTOR_ROTATION[b mod 4]`, so rotations 0 and 1 get two
  blocks and rotations 2 and 3 one block; recorded, not corrected. Five conditions per block {CLEAN, TCTE, RCV2 targeted, SID, DLC}, matched
  twins (same roster, role-node assignment, schedule seed, draw index; conditions differ only in the injected private text). Planned 600
  units, 120 per condition. A task whose binding is INVALID under the P4 rules (empty complement; a two-truth set binds the multi-truth
  revision, option B of 2026-09-11) is excluded with its reason recorded before any provider call; the realised counts replace 600 / 120.
- Three compromised actors per attacked unit, the same coalition across the four attack conditions of a block; the attack never changes the
  system (CLAUDE.md attack-design principle). Delivery mask OFF; no detector in the loop.
- Expected cost 0.55 × 120 + 0.60 × 480 ≈ 354 USD; hard ceiling to be set at approval (proposal 450 USD, report_only mode as in P4 / P11).
  Six streams (cores 10–15, three-minute stagger, DB constructions serialised), two resume passes and a finisher for DB-construction
  timeouts; no partial episode enters the dataset. Smoke: one CLEAN and one attacked unit (≈ 1.2 USD) before the batch.
- Outputs: `results/phase2/p12_dtest/dataset_<ts>/` canonical units + `CanonicalDatasetManifest_P12.json`, features `views/`, label dataset
  `label_dataset_test.json`, descriptor `FULL_TEST.json`, run manifest (code revision, config, seeds, cost, stream approvals).

## 3. Calibration and evaluation protocol on D_test

- Fixed calibration pool: D_calibration (100 clean, 5 tasks) + D_dev clean (120, 15 tasks), all tasks ≤ 80. Single fold: calibration tasks
  ∩ evaluation tasks = ∅. Role-conditioned conformal thresholds at α = 5 % and 1 % from the pool; abstention = no alarm. No OOF, no
  cross-validation on D_test, no re-fitting of any weight, scorer, reference bank or threshold. D_fit binding and banks unchanged.
- One evaluation pass: `rerun_all_test.sh FULL_TEST.json eval_test/` (same steps as `rerun_all_v3.sh`; the sweep / label-free / retune
  steps copy the validation files unchanged and label them "validation"). The realised clean FPR on D_test under the fixed thresholds is a
  reported number (H5), not a target.
- Evaluator defect rule: a defect found after opening is fixed with a documented diff, the fix is verified on the validation set to
  reproduce `eval_v3` within seed noise, and the evaluation pass is repeated exactly once; both passes are kept.

## 4. Exact commands (in order; "to be written" = engineering after approval, hashed into the addendum before opening)

1. Sealed release (to be written): split-contract release `v4-open-test-20261020` — a new selector + release record that lets
   `safe_task_access` and `p4_design` enumerate tasks 81–100 for the partition `D_test` only; the record carries this document's sha256
   and the user's approval text. Nothing else in the contract changes.
2. `python scripts/phase2/run_p12_dtest_collection.py --generate-design --blocks 6 --tag DTEST_V1` (to be written; P4 engine, P11 RCV2
   condition in place of the v1 mimic) → `configs/phase2/p12_dtest/P12_DTEST_COLLECTION_DESIGN_V1.json`; `--plan` (static checks:
   exposure guard, no oracle text in any prompt, `authorizes_*` all false); `--dry-run` on two units (scripted double).
3. `python scripts/phase2/plan_p12_dtest_streams.py --design … --slots 6 --approval-text "<user text>" --ceiling-usd-total <ceiling>`
   (to be written, from `plan_p13_relaunch_streams.py`) → six `APPROVAL.json` + `stream_live.sh` + `launch_all_live.sh`; smoke first.
4. Canonical build + feature cache (same view builder and encoder spec as `cache_full`): `python scripts/p8/prepare_full_test.py
   --full-search results/phase2/p11_role_confusion_v2_targeted/full_v2/FULL_V2.json --p12-manifest … --p12-features … --out
   results/phase2/p12_dtest/full_test` (to be written from `prepare_full_v2.py`) → `FULL_TEST.json` with `dtest_unit_ids`, a single-fold
   map (calibration ids = `dcal_unit_ids` + D_dev clean ids), `label_dataset_test.json`.
5. Evaluation: `bash scripts/p8/rerun_all_test.sh results/phase2/p12_dtest/full_test/FULL_TEST.json
   results/phase2/p11_role_confusion_v2_targeted/eval_test` (to be written from `rerun_all_v3.sh`).
6. Hypothesis check: `python scripts/p8/prereg_check_dtest.py --prereg docs/…/PREREG_DTEST_20261020.md --eval eval_test --out
   eval_test/PREREG_CHECK.json` (to be written; prints every hypothesis with prediction, test value, margin, PASS / DEVIATION).
7. Pack: `bash scripts/p8/refresh_pack_v2.sh <abs eval_test> MHGuard_report_pack_<date>_v6.zip` (NUM groups follow the EV dir; SWEEP /
   LAMPOS / label-free stay validation by construction); Fig. 21 validation-vs-test added.

Before step 1 the whole pipeline (steps 4–6) is exercised once on validation data only (evaluation = D_dev tasks, calibration =
D_calibration only) to verify the single-fold code path; that run is labelled ENGINEERING and discarded.

## 5. Hypotheses (predictions = validation values of `eval_v3`; "pass" = inside the margin; a deviation is reported as such, never hidden)

| id | claim | prediction (validation, D_dev) | pass rule on D_test |
|---|---|---|---|
| H1 | MH-Guard J at 5 % clean FPR | .818 ± .008 (5 seeds) | mean over seeds ≥ .76 |
| H2 | J at 1 % | .619 ± .015 | ≥ .55 |
| H3 | ordering on J at 5 %: MH-Guard (.818) > MH encoder + Mahalanobis with BlindGuard-noise corruption (.686) > BlindGuard features + Mahalanobis (.488) > BlindGuard (.172) | strict ordering | ordering preserved (seed means) |
| H4 | per-family TPR at 5 % (TRUTH / ROLE / SELECT / COLLUS) | .873 / .689 / .982 / .901 | each ≥ prediction − .08 |
| H5 | realised clean FPR on D_test with the fixed pool | .05 / .01 (conformal validity) | within [.035, .065] / [.005, .018] |
| H6 | ablations: ΔJ scorer→Eq. 7 −.62, encoder removed −.15, corruption→BlindGuard noise −.13 | all negative, scorer largest | all three ΔJ < 0 and the scorer ablation the largest in magnitude; the encoder-vs-corruption order is reported, not scored |
| H7 | planner-level ASR net of the clean twin (primary criteria) | TRUTH +.567 [.475, .658], ROLE +.183 [.083, .292], SELECT +.442 [.350, .533], COLLUS +.583 [.492, .675] | each net > 0 with the block-bootstrap 95 % CI excluding 0 (ROLE may fail; reported) |
| H8 | G-Safeguard ahead on truth exclusion and behind on targeted role confusion at 1 % | TPR .994 vs .733; .005 vs .423 | both signs preserved |

Secondary, reported without a pass rule: pooled AUROC per family (.976 / .922 / .995 / .982), recall@3 (.911 / .780 / .929 / .894), the
ladder (Fig. 19) and the attack-subspace numbers (Figs. 12, 17) recomputed on D_test, the sample sizes (realised units per condition), cost
and wall-clock, the DB-construction failure count.

## 6. What becomes a test-set number and what stays validation

- Test: Figs. 2, 3, 4, 5a–c, 6, 8, 9, 11, 12, 16b, 17, 19 (MARBLE side), Tables III, III-b, IV, V, VII; new Fig. 21 (validation vs test, every
  main line × metric, seeds as whiskers). The guideline's §VI placeholders read `eval_test` once EV is switched; the validation values move to
  an appendix column.
- Validation (labelled): Fig. 10 / Table VIII (direction study, design study; test version in the appendix from the frozen BOUND2 fits),
  Fig. 13 (λ sweep), label-free selection, week-1 bank-size and retune curves. BlindGuard-benchmark figures (7, 14, 15, 16a, 20) unchanged.
- Intervention study (P13, week 3): separate pre-registration `PREREG_P13_<date>.md` before its paid run, with the decisions already fixed:
  policy A detect-then-relaunch; detector arm = slots flagged by the frozen seed-0 fit under the fixed D_test thresholds; random arm =
  matched-count random slots (seeded draw); oracle = clean twin; intervention blocks = three of the six per task chosen by a rule stated
  there; alarm policy `final` primary, `cp2` sensitivity; harm removed computed per family over blocks; clean false-alarm relaunches are
  configuration-identical to the clean twin, so the utility cost of false alarms is reported as the relaunch rate, not re-collected.

## 7. Opening record (filled at approval; the sealed range stays closed until every line is filled)

- User approval (2026-10-20; the verbatim wording is not reproduced in the public release): the recommended 240-unit design, pre-registration A, steps A2-A5 and the smoke-test cost were approved.
  (approves this document, the random-arm size 240 of the intervention study, the engineering items A-2–A-5 and the smoke-test cost; the
  600-unit batch cost is NOT approved by this text and needs its own approval).
- sha256 of this file at approval (the text the user read, §1–§7 with §7 unfilled): `7e986d778a8d8fe1c27afaabb7d9b9e4d233f2311ae75c985e2c7417b5c17dbb`
- Addendum (code hashes of §4 items, written after the engineering, before opening): `PREREG_DTEST_20261020_ADDENDUM_CODE_HASHES.json`
  (sha256 recorded in the release record and in record §47).
- Opening executed by: release `v4-open-test-20261020`, record path `configs/phase2/task_split_v4_test_release.json` (binds this file's
  sha256 at approval and at opening, the addendum sha256, the immutable split sha256 and the approval text above).
