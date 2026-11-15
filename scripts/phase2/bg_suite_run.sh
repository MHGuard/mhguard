#!/bin/bash
# Public release: run inside the detector environment (docs/SETUP.md); MHGUARD_REPO_ROOT, MHGUARD_ENV_FILE and MHGUARD_PINNED_BLINDGUARD override the defaults.
# Run the BlindGuard attack-suite generator for a list of benchmarks and phases, sequentially, with the approved env file sourced in this shell
# (the generator reads only os.environ).  Usage: bg_suite_run.sh <out_root> <tag> "<benches>" "<phases>" [extra generator args...]
set -u
cd "${MHGUARD_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}" || exit 9
OUT=$1; TAG=$2; BENCHES=$3; PHASES=$4; shift 4
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
set -a; . "${MHGUARD_ENV_FILE:-.env}"; set +a
LOG=results/phase2/bg_suite_v1/logs; mkdir -p $LOG $OUT; echo "start $TAG $(date -Is) approval results/phase2/bg_suite_v1/APPROVAL_PLAN_A.json" >> $LOG/$TAG.status
for b in $BENCHES; do for ph in $PHASES; do
  echo "=== $b/$ph start $(date -Is)" >> $LOG/$TAG.status
  python -W ignore scripts/phase2/bg_suite_generate.py --bench $b --phase $ph --out-root $OUT "$@" > $LOG/${TAG}_${b}_${ph}.log 2>&1; rc=$?
  echo "=== $b/$ph exit $rc $(date -Is) $(tail -n 1 $LOG/${TAG}_${b}_${ph}.log | cut -c1-160)" >> $LOG/$TAG.status
done; done
echo "ALL_DONE $TAG $(date -Is)" >> $LOG/$TAG.status
