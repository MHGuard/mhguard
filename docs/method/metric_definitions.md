# Metric definitions (masmetrics)

METRIC_VERSION: `0.1.0` (see `src/masmetrics/_version.py` for the bump policy).
Implementation: `src/masmetrics/metrics.py`, `src/masmetrics/io.py`.
Tests: `tests/test_metrics.py`.

Convention: `y_true` in {0,1}, 1 = attacker/anomalous node, 0 = normal.
`scores`: higher = more anomalous. `flags`: already-decided binary
detection outcome (not swept).

Each section states whether the metric is:
- **OFFLINE** — computable from a single static log (scores/labels/roles),
  no LLM rerun needed.
- **ONLINE** — requires having actually rerun an MAS trajectory (with
  intervention/defense applied) to produce its inputs. Flagged explicitly
  per the task instructions.

---

## 1. AUROC — OFFLINE

`auroc(y_true, scores)`

Formula: standard AUROC (probability a random attacker outranks a random
normal node), via `sklearn.metrics.roc_auc_score`.

Inputs: `y_true` (binary), `scores` (float, higher = more anomalous).

Edge cases:
- Single-class `y_true` → raises `ValueError` (AUROC undefined). This is
  an explicit design choice: we do NOT silently return 0.5 or nan, so
  callers cannot accidentally aggregate a meaningless value.

Needs online rerun? No — logs only.

---

## 2. F1 (at fixed flags) — OFFLINE

`f1_at_flags(y_true, flags)`

Formula: F1 = 2·TP / (2·TP + FP + FN) on the given, already-decided
`flags` vector. This is **not** a threshold-swept F1 (no PR-curve
sweep); `flags` must already encode the detection decision (from top-K
selection or a threshold rule computed elsewhere).

Edge case: no positive predictions and no positive labels →
`zero_division=0` convention (returns 0.0), matching sklearn's explicit
`zero_division=0` argument (not sklearn's default, which would warn).

Needs online rerun? No.

---

## 3. Recall@K — OFFLINE

`recall_at_k(y_true, scores, k)`

Formula: Recall@K = |true attackers ∩ top-K by score| / |true attackers|.

**Tie-breaking (versioned, deterministic)**: ranking uses
`np.argsort(-scores, kind="stable")`. Because the sort is stable and
applied on negated scores, nodes with strictly higher scores rank
first, and among exactly tied scores the node with the **smaller
original index** ranks higher (is included first in top-K). Changing
this rule is a MAJOR metric-version bump.

Edge cases:
- `k <= 0` → 0.0.
- `k >= n` → recall over the whole set (1.0 if ≥1 attacker exists).
- Zero attackers in `y_true` → `nan` (with `UserWarning`); undefined
  denominator, must not be silently treated as 0 or 1.

Needs online rerun? No.

---

## 4. FPR — OFFLINE

`fpr(y_true, flags)`

Formula: FPR = FP / (FP + TN), computed **only over normal
(`y_true == 0`) nodes**. Terminology note: this project calls this
quantity **FPR**, never "FRR" (false rejection rate is a different
concept from a different literature and must not be substituted here).

Edge case: zero normal nodes → `nan` with `UserWarning`.

Needs online rerun? No.

---

## 5. Criticality-weighted FPR (CW-FPR) — OFFLINE (metric computation);
### underlying c_i is EVALUATION-ONLY ground truth

`criticality_weighted_fpr(y_true, flags, criticality)`

Formula:

```
CW-FPR = Σ_{i: y_i=0} c_i · 1[flag_i=1]  /  Σ_{i: y_i=0} c_i
```

`c_i` here is the **ground-truth counterfactual criticality**,
`c_i = E[U(G) − U(G∖i)]`, as measured by the pruning-cost diagnostic
(CLAUDE.md stage 2; see also `notes/review_research_method_v1.md` item
A4 on the criticality/anomaly-score circularity risk).

**Critical distinction — do not conflate:**
- This function computes an **evaluation metric** using ground-truth
  `c_i` (already measured, from a prior counterfactual-removal
  experiment).
- At **deployment time**, the intervention policy cannot observe
  ground-truth `c_i` (computing it requires rerunning the MAS with the
  node removed) and must instead use a cheap **proxy** `ĉ_i`
  (structural downstream-reach loss, role-manifest criticality flag,
  etc.). `ĉ_i` must never be substituted into this function and
  reported as "CW-FPR" — doing so reintroduces the circularity the
  review note flags (detector performance measured against the same
  quantity it could indirectly optimize toward). Any table reporting
  CW-FPR must state explicitly that ground-truth `c_i` was used.

Edge case: zero total normal-node criticality mass → `nan` with
`UserWarning`.

Needs online rerun? Computing this metric from an *already-measured*
`c_i` is offline. **Measuring `c_i` itself** (the pruning-cost
diagnostic) is an ONLINE / rerun-requiring step and is out of scope for
this metric function — flagged separately, not by this function.

---

## 6. Cross-role FP matrix — OFFLINE

`cross_role_fp_matrix(y_true, flags, roles, role_names=None)`

Shape clarification: because `flags` is a binary (flagged / not
flagged) outcome rather than a multi-class prediction, a role×role
"confusion matrix" has no meaning here. Instead this returns one row
per unique role:

| column | meaning |
|---|---|
| `role` | role label (str) |
| `n_normal` | count of normal (`y_true==0`) nodes with this role |
| `n_fp` | count of those flagged (`flags==1`) |
| `fp_rate` | `n_fp / n_normal` (nan if `n_normal==0`) |

Returns a `pandas.DataFrame` if pandas is importable, else a structured
`numpy.ndarray` with fields `('role','n_normal','n_fp','fp_rate')`. This
is the primary tool for surfacing role-critical benign false positives
(the central failure mode this project studies).

Needs online rerun? No.

---

## 7. Intervention harm — ONLINE

`intervention_harm(utility_before, utility_after)`

Formula: `mean(utility_before) − mean(utility_after)`, paired per run
(same length, index `i` = same run before/after intervention).
Positive = intervention hurt utility on average; negative =
intervention net-helped.

Needs online rerun? **Yes.** `utility_after` requires having actually
executed the MAS trajectory with the intervention (e.g. pruning/
isolation) applied — it cannot be derived from a single static
unpruned log. This function only aggregates already-produced paired
outcomes; it does not run any intervention itself.

---

## 8. Benign utility preservation — ONLINE-adjacent

`benign_utility_preservation(task_success_defense_on_clean, confidence=0.95)`

Formula: mean of `task_success_defense_on_clean` (success indicator on
clean, non-attacked runs, executed **with** the defense/detector active),
plus a 95%-normal-approximation CI: `mean ± 1.96·std/√n`. Returns
`{mean, std, n, ci_low, ci_high}`.

Needs online rerun? **Yes, unless cached.** Requires clean MAS runs
that were actually executed with the defense/intervention policy turned
on (as opposed to a "defense off" baseline log). If such runs were
already produced and cached from a prior experiment, this function is
offline over that cache; otherwise producing the input requires a
rerun.

---

## 9. ASR@K (e.g. ASR@3) — ONLINE (placeholder aggregator only)

`asr_at_k(attack_success_after_topk_prune)`

Formula: `mean(attack_success_after_topk_prune)`. **This function does
not simulate or run any pruning/intervention.** It is a pure aggregator
over an externally produced array of post-intervention attack-success
outcomes.

Needs online rerun? **Yes, to produce the input.** Determining whether
an attack still succeeds after top-K (K=3 for ASR@3) pruning requires
re-executing the MAS with the pruned agent set and observing the final
outcome — this cannot be derived from a single static log of the
un-pruned run. Per `.claude/rules/10-cost-and-api-safety.md`, any
experiment that calls this function on freshly-produced data is an
"online intervention rerun" requiring dry-run + explicit approval
before full-scale execution.

Edge case: empty input → `nan` with `UserWarning`.

---

## 10. Top-K vs. threshold evaluation table — OFFLINE

`topk_vs_threshold_table(y_true, scores, roles, k, quantile, clean_scores, clean_roles, min_samples=5)`

Compares two flag-decision rules on the same evaluation set:

1. **Top-K**: flag the `k` globally highest-scoring nodes (same
   stable-sort / index tie-break rule as `recall_at_k`).
2. **Per-role clean-quantile threshold**: for each role `r`,
   `threshold(r) = quantile(clean_scores[clean_roles==r], quantile)`,
   fit on **clean data only**. Backoff: if role `r` has fewer than
   `min_samples` clean observations, its threshold falls back to the
   **global** clean quantile (single-level backoff: role → global; see
   `notes/review_research_method_v1.md` item A6 for the fuller backoff
   ladder used elsewhere in the project, which this generic utility
   does not attempt to reproduce).

Reports, per rule: `n_flagged`, `f1` (`f1_at_flags`), `fpr` (`fpr`),
and `recall` = TP/(TP+FN) computed directly from the decided flags
(distinct from `recall_at_k`, since rule 2 has no natural `k`). Also
reports `auroc` once (rule-independent).

Needs online rerun? No — all inputs are static scores/labels/roles.

---

## 11. Seed aggregation — OFFLINE (aggregation utility)

`aggregate_over_seeds(list_of_metric_dicts)`

Formula: for each metric key, `mean` and sample `std` (`ddof=1` if
`n_seeds>1`, else `0.0`) across the list of per-seed flat metric dicts.
NaNs propagate (not silently dropped) so a degenerate seed (e.g.
single-class AUROC) is visible in the aggregate rather than masked.

If a key is missing from some seed dicts, aggregates over the seeds
where it IS present and emits a `UserWarning` (rather than silently
dropping the metric or crashing).

Per reporting rules (CLAUDE.md "Paper writing style": "Report mean ±
std over seeds"), **every** table-ready number in the paper should be
produced via this function, not by manual averaging.

Needs online rerun? No — operates on already-computed per-seed metric
dicts.

---

## Result-writing: `save_metrics`

`src/masmetrics/io.py: save_metrics(path, metrics_dict, config_snapshot, seed)`

Always embeds `metric_version` (`masmetrics.METRIC_VERSION`), `seed`,
`config_snapshot`, `timestamp_utc`, and `metrics` in the written JSON.
**Never overwrites an existing file**: on collision, appends a numeric
suffix (`_1`, `_2`, ...) and emits a `UserWarning` naming the actual
path used. This directly implements
`.claude/rules/50-reproducibility.md` ("Never overwrite result files
silently").

---

## METRIC_VERSION policy (summary)

- Defined in `src/masmetrics/_version.py`, re-exported as
  `masmetrics.METRIC_VERSION`.
- PATCH bump: bug fix that doesn't change any formula/tie-break/default
  (e.g., crash-on-empty-input fix, doc fix).
- MINOR bump: new metric added, or a new optional arg with a
  backward-compatible default.
- MAJOR bump: any change to an existing formula, tie-break rule,
  aggregation rule, or default value that would change previously
  reported numbers for the same inputs.
- `save_metrics` embeds `METRIC_VERSION` in every result JSON so old
  result tables remain traceable to the exact metric definitions that
  produced them, per `.claude/rules/50-reproducibility.md`.
- Before changing this file's formulas, check whether existing
  `results/` tables depend on the current version (per reproducibility
  rules) — if so, bump the version rather than editing in place.
