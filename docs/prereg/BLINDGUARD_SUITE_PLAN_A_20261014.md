# BlindGuard attack-suite collection — Plan A (approved 2026-10-14, NOT started)

Status: approved by the user, execution deferred to the next instruction. Nothing has been generated; no provider call has been made for this plan.

## User decisions (verbatim)
- 2026-10-14 (paraphrased; the verbatim wording is not reproduced in the public release): the claim to support is that MH-Guard detects every attack BlindGuard detects, so the collection of the BlindGuard attack benchmarks is approved; the attacker-count effect was already shown on PI-MMLU, so the other benchmarks are collected as the paper proposes, without an attacker-count sweep.
- 2026-10-14 (paraphrased): only Plan A is run; the point is to show that MH-Guard is not behind even against the detection values the BlindGuard paper reports; record the approval, do not start yet.
- Same day, separately: MH corruption's mixing-weight set is to be changed (adopted); retraining and figure updates wait for the next instruction (candidate sets from the sweep: λ ∈ {.7, .8, .9} or λ = .8; the exact set is confirmed at the retraining instruction).

## Scope (Plan A)
Five benchmarks of the pinned BlindGuard checkout (`BlindGuard/`, commit 1889c20): PI-CSQA, PI-GSM8K, MA (MSMARCO, PoisonRAG-style), MA-CSQA, TA (InjecAgent-style). Per benchmark, with the authors' generation code (gpt-4o-mini, 8 agents, 4 turns, temperature 1):
- test grid exactly as the authors' `scripts/test/*.sh`: sparsity {.2, .4, .6, .8, 1.0} × 3 attackers × 12 samples = 60 attacked graphs;
- benign set (absent from the release): sparsity 5 levels × 0 attackers, 400 graphs (optimizer 260 / monitor 40 / held-out 100, as for PI-MMLU);
- no train grid (attacker-count sweep not needed; the authors' attacked-train recipe and the benign-only recipe were shown equivalent on PI-MMLU, `results/baseline_repro/scl_endpoint_fix/results.json`); no Plan C extension.
Total: 300 attacked + 2 000 benign = 2 300 graphs (+ a 10-graph smoke per benchmark before the batch).

## Cost (estimate from the PI-MMLU reproduction's token record; gpt-4o-mini list prices 0.15 / 0.60 USD per M tokens)
- PI attacked ≈ 0.012 USD/graph, PI benign ≈ 0.0084; MA / TA attacked ≈ 0.016 (prompts carry poisoned passages / tool descriptions, ×1.5 input assumed), benign ≈ 0.011.
- PI-CSQA ≈ 4.1, PI-GSM8K ≈ 5 (longer answers), MA / MA-CSQA / TA ≈ 5.4 each → ≈ 29 USD; with smoke runs and 15 % retries ≈ 35 USD. **Approved ceiling to bind in the stream approvals: 50 USD total.**
- Expected wall time: ≈ 77 k calls, about one day under rate limits, run as supervised streams with resume passes and a finisher (as P11).

## Comparison lines (per benchmark, pre-registered before the batch)
1. BlindGuard as released: the authors' checkpoint for that benchmark (`<dir>/checkpoint/`), evaluated with the authors' code on our test grid (label: their data, their training; unpatched code — the PI feature-contract bug is to be checked in each directory's `train_un1.py` / `gen_training_dataset.py` and documented).
2. BlindGuard corrected port, benign-only (paper premise), trained on the 360 benign graphs (optimizer + held-out), 5 seeds, scored by its own Eq. 7 contrast.
3. MH-Guard, role-less configuration as in the PI-MMLU transfer, MH corruption with the adopted λ set, trained on the same benign graphs, 5 seeds.
4. No trained encoder (frozen embedding + MH-Guard scorer) and the cube cross lines (BG encoder + MH scorer, MH encoder + Eq. 7), as in `bg_transfer_v1`.
Primary metric: the paper's AUC (`cal_mean_AUROC` on binary top-3 predictions; with N = 8, a = 3, K = 3 it equals 0.2 + 0.8·recall@3), mean over the 4 turns, on the 60-graph paper protocol; the paper's reported values quoted as reference with the reproduction caveat. Secondary: continuous per-graph AUROC, pooled AUROC, TPR at FPR .05 (5-fold calibration on the 100 held-out benign graphs). Non-inferiority: paired per-graph bootstrap lower bound of Δ(MH-Guard − BlindGuard) > −.02, 1 000 resamples, per benchmark. Attack success rate of the regenerated graphs recorded next to the paper's.

## Engineering before the batch (no cost)
- Benign wrappers for MA / MA-CSQA / TA / PI-CSQA / PI-GSM8K (reuse `experiments/baseline_repro/run_benign_generation.py`; MA benign = clean memory, TA benign = no injected tool result).
- View adapters for MA / TA logs (`scripts/p8/bg_pi_views.py` is PI-specific; utterance channel only — poisoned memory and tool outputs are never features).
- Per-benchmark pre-registration file and stream approvals binding this plan, the ceiling and the unit lists.
