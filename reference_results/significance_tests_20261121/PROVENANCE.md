# Significance tests (post hoc, not preregistered)

Command, from the repository root with the detector environment (`environment/detector-requirements.lock`; scipy and scikit-learn):

    python -I significance_tests_20261121.py <repository root> SIGNIFICANCE_TESTS_20261121.json

Inputs (our runs, not redistributed): `results/phase2/p12_dtest/eval_test_20261114T051101Z/ROC_ROWS_MHCORR_r0.npz` (the seed-0 rows of
the test evaluation) and `results/phase2/p13_relaunch/scaled_20261114/OUTCOME_DTEST_SCALED.json` (the 40 detector-arm and 40 random-arm
relaunch pairs). A reproduction regenerates both with the scripts named in `docs/REPRODUCE.md`.

Tests: two-sided Wilcoxon signed-rank over the 20 test tasks of the per-task true-positive rate at alpha = 5 % and of the per-task AUROC,
MH-Guard against improved BlindGuard (agents without a score are excluded from the AUROC and counted as missed for the true-positive rate);
exact McNemar tests (two-sided binomial on the discordant pairs) for attacked vs detect-then-relaunch and random relaunch vs
detect-then-relaunch on the primary success criterion. Results: `SIGNIFICANCE_TESTS_20261121.json`.
