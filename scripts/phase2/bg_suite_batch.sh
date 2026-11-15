#!/bin/bash
# Public release: run inside the detector environment (docs/SETUP.md); MHGUARD_REPO_ROOT, MHGUARD_ENV_FILE and MHGUARD_PINNED_BLINDGUARD override the defaults.
# Plan A batch: five benchmarks in parallel (one bg_suite_run.sh each: test 60 then benign 400), approval results/phase2/bg_suite_v1/APPROVAL_PLAN_A.json, ceiling 50 USD.
cd "${MHGUARD_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}" || exit 9
OUT=$PWD/results/phase2/bg_suite_v1/raw; mkdir -p $OUT results/phase2/bg_suite_v1/logs; echo "batch start $(date -Is)" > results/phase2/bg_suite_v1/logs/batch.status
PIDS=""; for b in pi_csqa pi_gsm8k ma ma_csqa ta; do bash scripts/phase2/bg_suite_run.sh $OUT batch_$b "$b" "test benign" --concurrency 3 & PIDS="$PIDS $!"; done
wait $PIDS; echo "BATCH_ALL_DONE $(date -Is)" >> results/phase2/bg_suite_v1/logs/batch.status
