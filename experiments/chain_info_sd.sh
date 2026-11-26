#!/bin/bash
# 2026-11-11 (relaxed adoption rule): self-distilled set models WITH the info features (src/fit_qset.py --info --sd 0.5: soft targets from cross-fitted teachers,
# E16) for the groups of the new candidate (D2, D1, C3; 15 pipelines), prefixes qsetJ / qsetJN, and their test predictions on both test extractions.
# New files only.     bash experiments/chain_info_sd.sh ["D2 D1 C3"]
GRP=${1:-"D2 D1 C3"}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; TC3="$A data_proc/kata_gamesC1.pkl data_proc/kata_gamesC2.pkl data_proc/kata_gamesC3.pkl"; TD1="$TC3 data_proc/kata_gamesD1.pkl"; TD2="$TD1 data_proc/kata_gamesD2.pkl"
tab() { case $1 in C3) echo $TC3;; D1) echo $TD1;; D2) echo $TD2;; esac; }
fit() { g=$1; k=$2; cv=runs/cv_AB${g}d${k}_v5; ch=runs/cv_AB${g}o$k
  [ -f $cv/qsetJ_meta.json ] || $PY -I src/fit_qset.py $cv --table $(tab $g) --chan $ch --seeds 5 --seed $k --info --sd 0.5 --out-prefix qsetJ 2>&1 | grep -v Warning | tail -n 2 | cut -c1-160
  [ -f $cv/qsetJN_meta.json ] || $PY -I src/fit_qset.py $cv --table $(tab $g) --chan $ch --seeds 5 --seed $k --info --sd 0.5 --nset 5,10,15,20 --out-prefix qsetJN 2>&1 | grep -v Warning | tail -n 2 | cut -c1-160; }
worker() { for k in "$@"; do for g in $GRP; do fit $g $k; done; echo "pipeline set $k done $(date +%H:%M)"; done; }
worker 0 3 & worker 1 4 & worker 2 & wait; date; echo INFO_SD_MODELS_DONE
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
pred() { pre=$1; g=$2; w=$3; S=""; for k in 0 1 2 3 4; do S="$S runs/cv_AB${g}d${k}_v5"; done
  [ -f submission_${pre}${g}${w}_probs.npz ] || nice $PY -I src/predict_stack.py --tests $T --stack $S --cnn-ckpt runs/v5_policy/best.pt --workdir data_proc/test_feats$([ "$w" = b ] && echo 2) --skip-kata --profiles $P --profiles2 --agg qset --prior-target natural --agg-prefix $pre --out submission_${pre}${g}${w}.csv 2>&1 | grep -E 'pipelines|wrote|Error' | cut -c1-200; }
for g in $GRP; do pred qsetJ $g "" & pred qsetJN $g "" & pred qsetJ $g b & pred qsetJN $g b & wait; done; date; echo INFO_SD_PRED_DONE
