#!/bin/bash
# Public release: run inside the detector environment (docs/SETUP.md); MHGUARD_REPO_ROOT, MHGUARD_ENV_FILE and MHGUARD_PINNED_BLINDGUARD override the defaults.
# After the Plan A batch: per benchmark views -> split -> fits (2 lines x 5 seeds) -> evaluation -> paper AUC, the as-released checkpoint evaluation,
# then the suite summary.  Benchmarks run two at a time (GPU).  Usage: bg_suite_after_batch.sh [benches...]
set -u
cd "${MHGUARD_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}" || exit 9
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
ROOT=results/phase2/bg_suite_v1; B=${MHGUARD_PINNED_BLINDGUARD:-$PWD/BlindGuard}; LOG=$ROOT/logs; mkdir -p $LOG; BENCHES=${@:-pi_csqa pi_gsm8k ma ma_csqa ta}
declare -A CK=( [pi_gsm8k]="$B/PI/checkpoint_un2/gsm8k/20250701_143107-defend_type_SCL-hiddim_1024-latent_512-heads_8-layers_2-epochs_100-lr_0.001.pth" [ma]="$B/MA/checkpoint_un2/memory_attack/20250705_213925-defend_type_SCL-hiddim_1024-heads_8-layers_2-epochs_10-lr_0.001-dropout_0.2-wd_0.0002.pth" [ma_csqa]="$B/MA_CSQA/checkpoint_un2/memory_attack/20251006_233505-defend_type_SCL-hiddim_1024-heads_8-layers_2-epochs_20-lr_0.001-dropout_0.2-wd_0.0001-rep_type_0.pth" [ta]="$B/TA/checkpoint_un2/tool_attack/20260607_225353-defend_type_SCL-hiddim_1024-heads_8-layers_2-epochs_50-lr_0.001-dropout_0.2-wd_1e-05_rep_type_2.pth" )
declare -A TAMARG=( [ta]="--tam-dir MA" )
echo "after-batch start $(date -Is)" > $LOG/after_batch.status
one() { local b=$1
  bash scripts/phase2/bg_suite_pipeline.sh $b > $LOG/pipeline_$b.log 2>&1; echo "=== $b pipeline exit $? $(date -Is)" >> $LOG/after_batch.status
  if [ -n "${CK[$b]:-}" ]; then python -W ignore scripts/phase2/bg_suite_released_eval.py --bench $b --test-root $PWD/$ROOT/raw/$b/test --checkpoint "${CK[$b]}" ${TAMARG[$b]:-} --pkl $PWD/$ROOT/data/$b/released_test_dataset.pkl --out $PWD/$ROOT/RELEASED_$b.json > $LOG/released_$b.log 2>&1; echo "=== $b released exit $? $(date -Is)" >> $LOG/after_batch.status; fi
}
set -- $BENCHES
while [ $# -gt 0 ]; do one $1 & P1=$!; shift; if [ $# -gt 0 ]; then one $1 & P2=$!; shift; wait $P1 $P2; else wait $P1; fi; done
python scripts/phase2/bg_suite_summary.py $ROOT > $LOG/summary.log 2>&1; echo "=== summary exit $? $(date -Is)" >> $LOG/after_batch.status
echo "AFTER_BATCH_DONE $(date -Is)" >> $LOG/after_batch.status
