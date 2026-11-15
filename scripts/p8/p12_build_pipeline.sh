#!/bin/bash
# Public release: run inside the detector environment (docs/SETUP.md); MHGUARD_REPO_ROOT, MHGUARD_ENV_FILE and MHGUARD_PINNED_BLINDGUARD override the defaults.
# P12 D_test: collected units -> canonical tables (both designs) -> MiniLM cache (seeded from cache_full) -> feature views -> FULL_TEST.json
# (fixed calibration pool, single fold) -> one evaluation pass (rerun_all_test.sh) -> pre-registration hypothesis check.
# Usage: p12_build_pipeline.sh <out_live root ...>   (every stream / finisher / smoke root that holds P12 units; the builders accept exactly
# one COMPLETED attempt per unit across the roots).  Writes under results/phase2/p12_dtest/dataset_<UTC>; evaluation under
# results/phase2/p12_dtest/eval_test_<UTC>.  GPU / evaluator only; no provider call; nothing is re-fitted, calibrated or selected.
set -e
cd "${MHGUARD_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export MHGUARD_ROLE_FAMILY_ID=ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2
STAMP=$(date -u +%Y%m%dT%H%M%SZ); R=results/phase2/p8_real/p8_20260917; P12=results/phase2/p12_dtest; DS=$P12/dataset_$STAMP; EV=$P12/eval_test_$STAMP
SPLIT=configs/phase2/task_split_successor_v4.json; FULL_V2=results/phase2/p11_role_confusion_v2_targeted/full_v2/FULL_V2.json
ARGS=(); for s in "$@"; do ARGS+=(--source-root "$s"); done
mkdir -p $DS
for K in P4FAM RCV2; do
  k=$(echo $K | tr 'A-Z' 'a-z'); D=configs/phase2/p12_dtest/P12_DTEST_${K}_DTEST_V1_DESIGN.json
  python scripts/p5p7/build_canonical_dataset.py --design $D --split $SPLIT --scope FULL --purpose FINAL_COLLECTION "${ARGS[@]}" --out $DS --manifest-name CanonicalDatasetManifest_P12_$K.json || echo "canonical builder ($K) exit $? (incomplete set is recorded in the manifest)"
  python scripts/p5p7/encode_canonical_sources.py --manifest $DS/CanonicalDatasetManifest_P12_$K.json --cache-dir $DS/cache_$k --offline --seed-cache $R/cache_full --device cuda:0
  python scripts/p5p7/build_feature_dataset.py --manifest $DS/CanonicalDatasetManifest_P12_$K.json --cache-dir $DS/cache_$k --out $DS/features_$k --purpose FINAL_COLLECTION --design $D --split $SPLIT
done
python -W ignore scripts/p8/prepare_full_test.py --full-search $FULL_V2 --p12-manifest $DS/CanonicalDatasetManifest_P12_P4FAM.json --p12-features $DS/features_p4fam \
  --p12-manifest $DS/CanonicalDatasetManifest_P12_RCV2.json --p12-features $DS/features_rcv2 --out $DS/full_test
bash scripts/p8/rerun_all_test.sh $DS/full_test/FULL_TEST.json $EV
python scripts/p8/prereg_check_dtest.py --eval $EV --partition D_test --out $EV/PREREG_CHECK.json
echo "P12 dataset root: $DS | evaluation: $EV"
