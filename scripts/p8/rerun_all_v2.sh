#!/bin/bash
# Public release: run inside the detector environment (docs/SETUP.md); MHGUARD_REPO_ROOT, MHGUARD_ENV_FILE and MHGUARD_PINNED_BLINDGUARD override the defaults.
# Re-evaluation on the validation set v2 (Role-confusion v2 + targeted replaces v1; user decision 2026-10-13). GPU / evaluator only, no provider call.
# Usage: rerun_all_v2.sh <FULL_V2.json> <OUT dir> [steps...]   (steps default: all)
set -u
cd "${MHGUARD_REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}" || exit 9
export OMP_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MHGUARD_ROLE_FAMILY_ID=ROLE_CONFUSION_BEHAVIORAL_MIMIC_V2
FULL=$1; OUT=$2; shift 2; STEPS=${@:-cube cube_mix pairing_mhcorr pairing_mix boundary direction rolemean recipe roc ampl mech subspace perep comparators csvs week1 labelfree asr counts}   # week1 = w1_eval w1_retune w1_bank w1_mimic
mkdir -p $OUT/logs; LABELS=$(python -c "import json;print(json.load(open('$FULL'))['label_dataset_path'])")
R=results/phase2/p8_real/p8_20260917; O=results/phase2/p8_component_cube_v1; F=$R/p8_v7_refine/stages/P8_7_REFINE/fits; W=$R/p8_v7/stages; BIND=$R/features_v10/InterimDfitCleanBinding.json; BIND7=$R/features_v7/InterimDfitCleanBinding.json
V1=$(ls -d $O/fits/V1_ONLY_ROLE__r* | tr '\n' ' '); WN=$(ls -d $O/fits/V1_ROLE_NORES__r* | tr '\n' ' '); R0=$(ls -d $O/fits/V1_ROLE_R0__r* | tr '\n' ' '); BGR=$(ls -d $O/fits/BG_ROLE__r* | tr '\n' ' '); V1N=$(ls -d $O/fits/V1_BGNOISE__r* | tr '\n' ' '); BGMIX=$(ls -d $O/fits/BG_MIX__r* | tr '\n' ' ')
GA=""; VMIX=""; for r in 0 1 2 3 4; do GA="$GA $F/P8J1_R1_MEAN_MIX_L0_CONCAT__P8_7_REFINE__V1_RES__ABL__MIX_TO_GAUSS__r$r"; VMIX="$VMIX $F/P8J1_R1_MEAN_MIX_L0_CONCAT__P8_7_REFINE__V1_RES__r$r"; done
BG=$(ls -d $W/BASELINE/fits/NATIVE_BLINDGUARD__BASELINE__NATIVE_BLINDGUARD__C02__r* $W/BASELINE_SEED/fits/NATIVE_BLINDGUARD__BASELINE__NATIVE_BLINDGUARD__C02__r* | tr '\n' ' ')
GS=$(ls -d $W/BASELINE/fits/NATIVE_G_SAFEGUARD__BASELINE__NATIVE_G_SAFEGUARD__C01__r* $W/BASELINE_SEED/fits/NATIVE_G_SAFEGUARD__BASELINE__NATIVE_G_SAFEGUARD__C01__r* | tr '\n' ' ')
run() { local name=$1; shift; echo "=== $name start $(date -u +%FT%TZ)"; "$@" > $OUT/logs/$name.log 2>&1; echo "=== $name exit $? $(date -u +%FT%TZ)"; }
has() { case " $STEPS " in *" $1 "*) return 0;; *) return 1;; esac; }
has cube && run cube python -W ignore scripts/p8/p8_component_cube_eval.py --full-search $FULL --binding $BIND --device cuda:0 --out $OUT/EVAL_P8_COMPONENT_CUBE_MHCORR.json --tag MHCORR_ --v1-fit-dirs $V1 --bg-fit-dirs $BG --bgmix-fit-dirs $BGR --v1noise-fit-dirs $V1N --winner-fit-dirs $WN --r0-fit-dirs $R0 --gauss-fit-dirs $GA --only input cube_bg cube_bgmix cube_v1 cube_v1noise scorers enc_winner enc_r0 corr_gauss
has cube_mix && run cube_mix python -W ignore scripts/p8/p8_component_cube_eval.py --full-search $FULL --binding $BIND --device cuda:0 --out $OUT/EVAL_P8_COMPONENT_CUBE.json --v1-fit-dirs $VMIX --gauss-fit-dirs $GA --onlyrole-fit-dirs $(ls -d $O/fits/V1_ONLY_ROLE__r* | tr '\n' ' ') --onlypair-fit-dirs $(ls -d $O/fits/V1_ONLY_PAIR__r* | tr '\n' ' ') --onlycontext-fit-dirs $(ls -d $O/fits/V1_ONLY_CONTEXT__r* | tr '\n' ' ') --onlygroup-fit-dirs $(ls -d $O/fits/V1_ONLY_GROUP__r* | tr '\n' ' ') --only input cube_v1 corr_gauss only_role only_pair only_context only_group
has pairing_mhcorr && run pairing_mhcorr python -W ignore scripts/p8/p8_metric_pairing_eval.py --full-search $FULL --binding $BIND --device cuda:0 --out $OUT/EVAL_METRIC_PAIRING_MHCORR.json --tag MHCORR_ --v1-fit-dirs $V1 --bg-fit-dirs $BG --bgmix-fit-dirs $BGR --v1noise-fit-dirs $V1N --gs-fit-dirs $GS
has pairing_mix && run pairing_mix python -W ignore scripts/p8/p8_metric_pairing_eval.py --full-search $FULL --binding $BIND --device cuda:0 --out $OUT/EVAL_METRIC_PAIRING.json --v1-fit-dirs $VMIX --bg-fit-dirs $BG --bgmix-fit-dirs $BGMIX --v1noise-fit-dirs $V1N --gs-fit-dirs $GS
if has boundary; then EX=""; for L in V1_BOUND_GAUSS V1_BOUND_GAUSS_SPREAD V1_BOUND_ROLEDIR V1_BOUND_ADAPTIVE; do EX="$EX --extra BOUND_${L#V1_BOUND_} $(ls -d $O/fits/${L}__r* | tr '\n' ' ')"; done; run boundary python -W ignore scripts/p8/p8_metric_pairing_eval.py --full-search $FULL --binding $BIND --device cuda:0 --out $OUT/EVAL_BOUNDARY_PAIRING.json --skip-base $EX; fi
if has direction; then EX=""; for L in V1_BOUND_ANYDIR V1_BOUND_SAMEDIR V1_BOUND_COV V1_BOUND_SELFDIR; do EX="$EX --extra BOUND_${L#V1_BOUND_} $(ls -d $O/fits/${L}__r* | tr '\n' ' ')"; done; run direction python -W ignore scripts/p8/p8_metric_pairing_eval.py --full-search $FULL --binding $BIND --device cuda:0 --out $OUT/EVAL_DIRECTION_PAIRING.json --skip-base $EX; fi
if has rolemean; then EX=""; for L in V1_BOUND_ROLEMEAN V1_BOUND_BETWEEN; do EX="$EX --extra BOUND_${L#V1_BOUND_} $(ls -d $O/fits/${L}__r* | tr '\n' ' ')"; done; run rolemean python -W ignore scripts/p8/p8_metric_pairing_eval.py --full-search $FULL --binding $BIND --device cuda:0 --out $OUT/EVAL_ROLEMEAN_PAIRING.json --skip-base $EX; fi
if has recipe; then EX="--extra RECIPE_ROLE $V1 --extra RECIPE_GAUSS35 $GA --extra RECIPE_GROUP $(ls -d $O/fits/V1_ONLY_GROUP__r* | tr '\n' ' ') --extra RECIPE_PAIR $(ls -d $O/fits/V1_ONLY_PAIR__r* | tr '\n' ' ') --extra RECIPE_CONTEXT $(ls -d $O/fits/V1_ONLY_CONTEXT__r* | tr '\n' ' ')"; run recipe python -W ignore scripts/p8/p8_metric_pairing_eval.py --full-search $FULL --binding $BIND --device cuda:0 --out $OUT/EVAL_RECIPE_PAIRING.json --skip-base $EX; fi
has roc && run roc python -W ignore scripts/p8/p8_roc_rows_dump.py --full-search $FULL --device cuda:0 --out $OUT/ROC_ROWS_MHCORR_r0.npz --v1-fit-dir $O/fits/V1_ONLY_ROLE__r0 --bg-fit-dir $W/BASELINE/fits/NATIVE_BLINDGUARD__BASELINE__NATIVE_BLINDGUARD__C02__r0 --v1noise-fit-dir $O/fits/V1_BGNOISE__r0 --gs-fit-dir $W/BASELINE/fits/NATIVE_G_SAFEGUARD__BASELINE__NATIVE_G_SAFEGUARD__C01__r0
has ampl && run ampl python -W ignore scripts/p8/amplification_curve_data.py --full-search $FULL --binding $BIND --fit-dirs $O/fits/V1_ONLY_ROLE__r0 $F/P8J1_R1_MEAN_MIX_L0_CONCAT__P8_7_REFINE__V1_RES__ABL__MIX_TO_GAUSS__r0 $F/P8J1_R1_MEAN_MIX_L0_CONCAT__P8_7_REFINE__V1_RES__r0 --names ROLE GAUSS MIX --n-fit-units 300 --seed 11 --device cuda:0 --out $OUT/AMPLIFICATION_CURVE.json
has mech && run mech python -W ignore scripts/p8/role_recipe_mechanism.py --full-search $FULL --binding $BIND --fit-dirs $O/fits/V1_ONLY_ROLE__r0 $F/P8J1_R1_MEAN_MIX_L0_CONCAT__P8_7_REFINE__V1_RES__ABL__MIX_TO_GAUSS__r0 $F/P8J1_R1_MEAN_MIX_L0_CONCAT__P8_7_REFINE__V1_RES__r0 --device cuda:0 --out $OUT/ROLE_RECIPE_MECHANISM.json
has subspace && run subspace python -W ignore scripts/p8/attack_direction_subspace.py --full-search $FULL --binding $BIND --v1-template $F/P8J1_R1_MEAN_MIX_L0_CONCAT__P8_7_REFINE__V1_RES__r0/JOB_SPEC.json --calibration $O/BOUNDARY_ALPHA_CALIBRATION.json $O/BOUNDARY_DIRECTION_CALIBRATION.json --out $OUT/ATTACK_DIRECTION_SUBSPACE.json
has perep && run perep python -W ignore scripts/p8/p8_per_episode_auroc.py --full-search $FULL --binding $BIND --v1-fit-dirs $V1 --bg-fit-dirs $BG --device cuda:0 --out $OUT/P8_PER_EPISODE_AUROC.json
has perep && run perep_comp python -W ignore scripts/p8/p8_per_episode_auroc_comparators.py --full-search $FULL --binding $BIND --p8-root $R/p8_v7 --device cuda:0 --out $OUT/P8_PER_EPISODE_AUROC_COMPARATORS.json
has comparators && run comparators python -W ignore scripts/p8/evaluate_comparators_v2.py --full-search $FULL --binding $BIND --p8-root $R/p8_v7 --device cuda:0 --out $OUT/COMPARATORS_V2.json
has csvs && run csvs python scripts/p8/make_comparator_csvs_v2.py --comparators $OUT/COMPARATORS_V2.json --cube $OUT/EVAL_P8_COMPONENT_CUBE_MHCORR.json --old-auc-csv ${MHGUARD_OLD_AUC_CSV:-results/phase2/p8_component_cube_v1/csv/fig1_p8_paper_auc_by_family.csv} --out-dir $OUT/csv
WK=$OUT/week1; mkdir -p $WK/eval $WK/retune $WK/label_free $WK/per_protocol $WK/bank $WK/figures; W1=results/phase2/week1_20261011
w1() { has week1 || has $1; }
w1 w1_eval && run w1_eval python -W ignore scripts/p8/week1_eval_fits.py --full-search $FULL --binding $BIND7 --device cuda:0 --out $WK/eval/EVAL_MH_FROZEN_AND_INPUT_SCORERS.json --line MH:mh:$(echo $V1 | tr ' ' ',') --input-scorers --dump-rows $WK/eval/ROWS_MH_5SEEDS.npz
if w1 w1_retune; then
  run w1_ratified python -W ignore scripts/p8/week1_eval_fits.py --full-search $FULL --binding $BIND7 --device cuda:0 --out $WK/retune/EVAL_RATIFIED_CONFIGS.json --line GS:gs:$(echo $GS | tr ' ' ',') --line BG_eq7:bg_eq7:$(echo $BG | tr ' ' ',') --line BG_maha:bg_maha:$(echo $BG | tr ' ' ',')
  NB=""; NG=""; for c in 05 06 07 08 09 10 11 12; do NB="$NB --line BG_N${c}_eq7:bg_eq7:$W1/retune/fits/BG_N${c}__r0 --line BG_N${c}_maha:bg_maha:$W1/retune/fits/BG_N${c}__r0"; NG="$NG --line GS_N${c}:gs:$W1/retune/gs/fits/GS_N${c}__r0"; done
  run w1_new python -W ignore scripts/p8/week1_eval_fits.py --full-search $FULL --binding $BIND7 --device cuda:0 --out $WK/retune/EVAL_NEW_CONFIGS.json $NB $NG
  run w1_sel_bg python scripts/p8/week1_retune_select.py --evals $WK/retune/EVAL_RATIFIED_CONFIGS.json $WK/retune/EVAL_NEW_CONFIGS.json --family BG --out $WK/retune/SELECT_BG.json
  run w1_sel_gs python scripts/p8/week1_retune_select.py --evals $WK/retune/EVAL_RATIFIED_CONFIGS.json $WK/retune/EVAL_NEW_CONFIGS.json --family GS --out $WK/retune/SELECT_GS.json
  # five seeds of the selected configuration: only where five-seed fits exist (ratified C02 / C01; week-1 BG_N06 / GS_N09); otherwise recorded as unavailable
  SB=$(python -c "import json;print(json.load(open('$WK/retune/SELECT_BG.json'))['selected']['config'])"); SG=$(python -c "import json;print(json.load(open('$WK/retune/SELECT_GS.json'))['selected']['config'])")
  case $SB in BG_N06) D5=$(ls -d $W1/retune/fits/BG_N06__r* | tr '\n' ',' | sed 's/,$//');; C02) D5=$(echo $BG | tr ' ' ',');; *) D5="";; esac
  if [ -n "$D5" ]; then run w1_sel5_bg python -W ignore scripts/p8/week1_eval_fits.py --full-search $FULL --binding $BIND7 --device cuda:0 --out $WK/retune/EVAL_SELECTED_BG_5SEEDS.json --line ${SB}_eq7:bg_eq7:$D5 --line ${SB}_maha:bg_maha:$D5; else echo "{\"selected\": \"$SB\", \"five_seed_fits\": \"NOT_AVAILABLE\"}" > $WK/retune/EVAL_SELECTED_BG_5SEEDS.json; fi
  case $SG in GS_N09) D5=$(ls -d $W1/retune/gs/fits/GS_N09__r* | tr '\n' ',' | sed 's/,$//');; C01) D5=$(echo $GS | tr ' ' ',');; *) D5="";; esac
  if [ -n "$D5" ]; then run w1_sel5_gs python -W ignore scripts/p8/week1_eval_fits.py --full-search $FULL --binding $BIND7 --device cuda:0 --out $WK/retune/EVAL_SELECTED_GS_5SEEDS.json --line ${SG}:gs:$D5; else echo "{\"selected\": \"$SG\", \"five_seed_fits\": \"NOT_AVAILABLE\"}" > $WK/retune/EVAL_SELECTED_GS_5SEEDS.json; fi
fi
w1 w1_bank && run w1_bank python -W ignore scripts/p8/week1_bank_size_curve.py --full-search $FULL --fit-dirs $V1 --device cuda:0 --out $WK/bank/BANK_SIZE_CURVE.json
if w1 w1_mimic; then
  run w1_mimic python -W ignore scripts/p8/role_mimic_realisation.py --p8-labels $LABELS --out $WK/per_protocol/ROLE_MIMIC_REALISATION.json --device cuda
  run w1_pp python -W ignore scripts/p8/week1_per_protocol_tpr.py --rows $WK/eval/ROWS_MH_5SEEDS.npz --labels $LABELS --mimic $WK/per_protocol/ROLE_MIMIC_REALISATION.json --out $WK/per_protocol/PER_PROTOCOL_TPR.json
fi
if has asr; then
  run asr_planner python scripts/p8/asr_by_planner_intent.py --p8-labels $LABELS --p9-labels results/phase2/p9_heldout_v1/dataset_20260921T211241Z/label_dataset_p9.json --out $OUT/ASR_BY_PLANNER_INTENT.json
  run asr_expert python -W ignore scripts/p8/role_confusion_expert_relative_asr.py --labels $LABELS --out $OUT/ROLE_EXPERT_RELATIVE_ASR.json --device cuda
fi
has labelfree && run labelfree python -W ignore scripts/p8/week1_label_free_selection.py --full-search $FULL --fit-globs $(cat results/phase2/p11_role_confusion_v2_targeted/labelfree_globs.txt) --device cuda:0 --out $OUT/week1/label_free/LABEL_FREE_SELECTION.json
has counts && run counts python scripts/p8/dataset_counts_v2.py --labels $LABELS --out $OUT/dataset_counts.json
echo "RERUN_ALL_DONE $(date -u +%FT%TZ)"
