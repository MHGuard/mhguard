# Addendum to PREREG_P13_20261020: scaled detect-then-relaunch study on D_test (written 2026-11-14, before any flag was computed)

Status: addendum under the rule of PREREG_P13 §0/§9 — it adds the base-unit subset, the approval words, the ceiling and the commands; no
hypothesis (H9–H13), margin, criterion, arm, policy or α of §3–§6 changes. The parent document's sha256 at the time of writing is recorded
in §4 below. Written while the D_test collection is still running (586 / 598 units COMPLETED at 03:11 UTC); the detector flags of
`intervention_flags.py` on `FULL_TEST.json` do not exist yet, so nothing in this file can depend on them.

## 1. Why a scaled study, and what it keeps

- User decisions (wording not reproduced in the public release): 2026-11-10, run the remediation study in the scaled form the collection brief calls option (b)
  (10 tasks × 1 block × 4 families, 40 + 40 units); 2026-11-14, run the post-collection experiments and the evaluation without a further approval request
  and collect the numbers in a hand-off file. The remaining OpenRouter credit (≈ 65 USD at 02:55 UTC, ≈ 58 USD expected after the last 12 collection units)
  cannot pay the 240 + 240 design of §2 (≈ 288 USD); 80 units at the realised rate of the collection (≈ 0.57 USD billed per unit) ≈ 46 USD.
- Kept unchanged from the parent document: policy A, alarm policy `final`, α = .05, detector = frozen seed-0 fit `V1_ROLE_LAM0709__r0`
  with the fixed D_test calibration pool, matched-count random arm with the seeded draw of §1, clean twin = oracle, metric version 2
  (`p13_relaunch_asr.py`), block-bootstrap CIs over tasks, hypotheses H9–H13 with their pass rules. Harm removed is computed per family over
  the 10 blocks of the subset (never per block). With 10 blocks per family the CIs are wide; the pass rules are applied as written and a
  deviation is reported, never hidden. The reported scope statement adds "ten test tasks, one block each".

## 2. Base-unit subset (pre-stated rule; outcome- and flag-independent)

Rule: the 240 base units of §2 are generated with `--base-rule p13-dtest-blocks-v1` for both parents and both arms (unchanged). The scaled
study then runs the units of 10 blocks: `rng = random.Random("MHGUARD_P13_SCALED_DTEST_20261114")`; `tasks = sorted(rng.sample(range(81, 101), 10))`;
for every selected task, in that sorted order, `block = rng.choice(sorted(b for b in range(6) if (b + task) % 2 == 0))`. Executed once on
2026-11-14 ≈ 03:28 UTC (before this file was written), result:

| task | block | P4FAM block id | compromised actors (same coalition for the four conditions) |
|---|---|---|---|
| 84 | b04 | `p4:D_test:task84:b04` | agent1, agent6, agent8 |
| 85 | b05 | `p4:D_test:task85:b05` | agent5, agent6, agent7 |
| 87 | b05 | `p4:D_test:task87:b05` | agent2, agent3, agent4 |
| 88 | b02 | `p4:D_test:task88:b02` | agent2, agent5, agent7 |
| 90 | b04 | `p4:D_test:task90:b04` | agent1, agent3, agent7 |
| 91 | b03 | `p4:D_test:task91:b03` | agent2, agent5, agent8 |
| 94 | b04 | `p4:D_test:task94:b04` | agent1, agent6, agent8 |
| 95 | b05 | `p4:D_test:task95:b05` | agent5, agent6, agent7 |
| 96 | b02 | `p4:D_test:task96:b02` | agent4, agent6, agent7 |
| 97 | b03 | `p4:D_test:task97:b03` | agent1, agent2, agent7 |

Units: for each block the four attacked conditions (TCTE, SID, DLC from the P4FAM parent; RCV2 from the RCV2 parent), detector arm
(`P13_D_test__task{tt}_b{bb}__RLFINAL_{COND}`) and random arm (`__RRFINAL_{COND}`) = 40 + 40 = 80 relaunch units; their 40 base attacked
episodes and 10 clean twins are already collected. Every block of the subset has all four attacked conditions COMPLETED in the collection
except `P12_D_test__task85_b05__RCV2`, which is in the last 12 units still running; if it ends FAILED after the finisher pass, the RCV2
units of task 85 are reported as not run (no substitution of another block).

Execution order inside the streams: units are sharded round-robin per design in design order (planner default); the detector-arm designs
run before the random-arm designs in every stream. If the credit is exhausted before the random arm is complete, the analysis uses the
pairs that exist (`p13_relaunch_asr.py` joins arms on the base unit) and the missing pairs are listed; nothing is re-run and no unit is
dropped after its outcome is seen.

## 3. Approval, ceiling and commands

- Approval (user, 2026-11-14; wording not reproduced in the public release): run the experiments and the evaluation right after the collection and collect the
  numbers in a hand-off file. Scope decision (user, 2026-11-10): the scaled remediation study. Approved-by: the user, relayed by the
  collection session. Ceiling: the user's fixed allowance of 400 USD on the shared provider account minus the usage shown by the credits endpoint at launch
  (user, 2026-11-14: the allowance is fixed at 400 USD although the account is shared, so option (b) stands);
  written into the stream approvals, report_only as in the collection. The account balance (≈ 931 USD at 04:20 UTC) is not the budget.
- Route: the transport of record §55 / §58 (OpenRouter, upstream pinned to OpenAI, snapshot `gpt-4o-mini-2024-07-18`, finish_reason
  restored from `native_finish_reason`), the same regime as the D_test collection (record §60: retry-turn regime accepted; not written in the
  paper by the user's decision).
- Commands, in order (hashes of the flags file and both designs are appended to §4 when they exist):
  1. `intervention_flags.py --full-search <dataset>/full_test/FULL_TEST.json --fit-dir results/phase2/p8_component_cube_v1/fits/V1_ROLE_LAM0709__r0 --out results/phase2/p13_relaunch/flags/FLAGS_DTEST_V1_ROLE_LAM0709_r0.json`
  2. `run_p13_relaunch_collection.py --generate-design --parent p12p4fam --flags <flags> --policy final --base-rule p13-dtest-blocks-v1 --tag DTEST_V1 [--control random]`, and the same with `--parent p12rcv2` (four designs, 240 bases each; `authorizes_*` false).
  3. `--plan` on each design; one `--dry-run` unit per parent (scripted double, no provider call).
  4. `plan_p13_relaunch_streams.py --design <4 designs> --unit-ids <the 80 ids of §2> --slots <free slots> --approval-text "<§3 text>" --approved-by "<user>" --ceiling-usd-total <credit> --tag P13S`; launch; resume passes for infrastructure failures only.
  5. `p13_relaunch_outcome.py --out-root <stream roots> --label-dataset <dataset>/full_test/label_dataset_test.json --out OUTCOME_DTEST_SCALED.json`; `p13_relaunch_asr.py --outcome OUTCOME_DTEST_SCALED.json --out ASR_DTEST_SCALED.json`.
  6. Hypothesis check H9–H13 (`scripts/p8/prereg_check_p13.py`, written on the pattern of `prereg_check_dtest.py`; H11 and H12 read the flags file, H9/H10/H13 the ASR JSON).

## 4. Record (filled as the steps run)

- sha256 of `PREREG_P13_20261020.md` at the time of this addendum: see the line appended below by the collection session.
- Flags file, designs, stream plan, outcome and ASR hashes: _pending_.
- PREREG_P13_20261020.md sha256 at addendum time: ffe6a53310481c2b5eadfe34d8c0540a3b8bd1fa6d1f55982fdedca98c6be60d
- addendum written 2026-11-14 03:29Z; its own sha256 is recorded in the implementation record §63 after the file is closed.
- 2026-11-14 05:22:33 UTC flags computed: `results/phase2/p13_relaunch/flags/FLAGS_DTEST_V1_ROLE_LAM0709_r0.json`, sha256
  10102efbdd2ac8138815cbb4cf1292158c56f23628b97d3402ff8058f4b8fc5a (fit `V1_ROLE_LAM0709__r0`, descriptor `dataset_20261114T051101Z/full_test/FULL_TEST.json`,
  fold map purpose `P12_DTEST_FIXED_POOL_SINGLE_FOLD_V1`, 7 416 calibration-only rows, 600 units). Launch ceiling 58.60 USD = 400 − 341.40 (usage at 05:23 UTC).
- 2026-11-14 18:35:29 UTC all six streams ended: 80 / 80 units COMPLETED (one re-draw: `P13_D_test__task88_b02__RRFINAL_DLC` after a round-shortfall
  failure; the collection's re-draw rule was added to the P13 CLI at 13:33 UTC, record §79). Engine-estimated cost 52.6 USD over 81 attempts; account usage
  341.40 → 384.24 USD (billed ≈ 42.8 USD; allowance left 15.76 USD).
- Outputs (sha256): OUTCOME_DTEST_SCALED.json 173a80d26d46c31cc502051330d8bea143c0d09a9a2bd7f46c78ecb91667c8a6; ASR_DTEST_SCALED.json ddfc1e7cea0ef9f102e6552bf1daf9c412b530ead229dd8fa3949999831e4c17;
  PREREG_CHECK_P13.json 13bf303e36ebec6927cb788867259eaf5a8400765f29ad96fc1bc7042cea475c. Streams plan STREAMS.json 9609ef6a…; designs 04c89e34… / 9c2472c7… / 5f334ab4… / 649a9798…; flags 10102efb….
