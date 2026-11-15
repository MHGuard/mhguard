#!/bin/bash
# Public release: run inside the detector environment (docs/SETUP.md); MHGUARD_REPO_ROOT, MHGUARD_ENV_FILE and MHGUARD_PINNED_BLINDGUARD override the defaults.
# v2 (2026-10-15): the evaluators glob <fits>/<LINE>__r*, and bg_transfer_train.py writes <out>/fits/<LINE>__r*; v1 passed --fits $FITS and therefore scored only the training-free lines.  Fixed: --fits $FITS/fits.
# Plan A pipeline for one benchmark after generation: views -> train360-style split -> fits (BG_NATIVE corrected port, MH_V1_RES_TASK role-less MH-Guard;
# 5 seeds) -> evaluation (per-graph AUROC, TPR@5 %) -> paper AUC (authors' top-3 metric).  GPU only, no provider call.
# Usage: bg_suite_pipeline.sh <bench> [steps...]   steps: views split train eval paper (default all)
set -u
cd "${MHGUARD_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}" || exit 9
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
B=$1; shift; STEPS=${@:-views split train eval topk paper}; ROOT=results/phase2/bg_suite_v1; RAW=$ROOT/raw/$B; DATA=$ROOT/data/$B; FITS=$ROOT/fits/$B; mkdir -p $DATA $FITS/fits $ROOT/logs
has() { case " $STEPS " in *" $1 "*) return 0;; *) return 1;; esac; }
run() { local name=$1; shift; echo "=== $B $name start $(date -u +%FT%TZ)"; "$@" > $ROOT/logs/pipe_${B}_$name.log 2>&1; echo "=== $B $name exit $? $(date -u +%FT%TZ)"; }
has views && run views python -W ignore scripts/p8/bg_suite_views.py --raw-root $RAW --bench $B --out $DATA --device cuda:0
has split && run split python - <<EOF
import json, pathlib
d = pathlib.Path("$DATA"); s = json.load(open(d / "SPLIT.json"))
t = {"seed": s["seed"], "derived_from": "SPLIT.json (same monitor graphs)", "benign_optimizer": sorted(s["benign_optimizer"] + s["benign_heldout"]), "benign_monitor": s["benign_monitor"], "benign_heldout": [], "attack_test": s["attack_test"],
     "note": "train360-style (PI-MMLU protocol of 2026-09-23): every benign graph except the monitor graphs trains the benign-only lines; the FPR threshold comes from the monitor graphs; AUROC and the paper AUC are unaffected"}
json.dump(t, open(d / "SPLIT_train360.json", "w"), indent=1); print({k: (len(v) if isinstance(v, list) else v) for k, v in t.items()})
EOF
if has train; then for L in BG_NATIVE MH_V1_RES_TASK; do run train_$L python -W ignore scripts/p8/bg_transfer_train.py --data $DATA --out $FITS --line $L --replicates 0 1 2 3 4 --max-updates 6000 --device cuda:0 --split $DATA/SPLIT_train360.json; done; fi
has eval && run eval python -W ignore scripts/p8/bg_transfer_evaluate.py --data $DATA --fits $FITS/fits --device cuda:0 --out $ROOT/EVAL_BG_SUITE_${B}.json --lines MH_V1_RES_TASK BG_NATIVE --split $DATA/SPLIT_train360.json --calib-from monitor
has topk && run topk python -W ignore scripts/p8/bg_transfer_topk.py --data $DATA --fits $FITS/fits --split $DATA/SPLIT_train360.json --device cuda:0 --out $ROOT/TOPK_BG_SUITE_${B}.json --lines BG_NATIVE MH_V1_RES_TASK INPUT_NO_ENCODER INPUT_CUR_EQ7
has paper && run paper python -W ignore scripts/p8/bg_transfer_paper_auc.py --data $DATA --fits $FITS/fits --split $DATA/SPLIT_train360.json --device cuda:0 --out $ROOT/PAPER_AUC_BG_SUITE_${B}.json --lines BG_NATIVE MH_V1_RES_TASK
echo "PIPELINE_DONE $B $(date -u +%FT%TZ)"
