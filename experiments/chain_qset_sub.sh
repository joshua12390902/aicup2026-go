#!/bin/bash
# Question-level set models (src/fit_qset.py, PLAN 2026-11-06 10:50) for every pipeline of the production blend: two sets per pipeline like
# the question GBMs (qset: sizes 1-20; qsetN: sizes 5,10,15,20), their test predictions (predict_stack.py --agg qset, on the features
# already extracted), and the blend with the question GBMs:
#   GBM files (C3 on both test extractions, C1, fixed; weights 2:1:1 as submission_c3x.csv) x (1 - W) + set-model files (same pattern) x W.
#   bash experiments/chain_qset_sub.sh [W=0.5] [out=submission_qs.csv]
W=${1:-0.5}; OUT=${2:-submission_qs.csv}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; TC1="$A data_proc/kata_gamesC1.pkl"; TC3="$TC1 data_proc/kata_gamesC2.pkl data_proc/kata_gamesC3.pkl"; F=data_proc/kata_gamesF.pkl
fit() { cv=$1; ch=$2; k=$3; shift 3
  [ -f $cv/qset_meta.json ] || $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  [ -f $cv/qsetN_meta.json ] || $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --nset 5,10,15,20 --out-prefix qsetN 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160; }
SC3=""; SC1=""; SF=""
for k in 0 1 2 3 4; do s=$([ $k = 0 ] && echo "" || echo r$k); SC3="$SC3 runs/cv_ABC3d${k}_v5"; SC1="$SC1 runs/cv_ABC1d${k}_v5"; SF="$SF runs/cv_ABf${s}_v5"
  fit runs/cv_ABC3d${k}_v5 runs/cv_ABC3o$k $k $TC3; fit runs/cv_ABC1d${k}_v5 runs/cv_ABC1o$k $k $TC1; fit runs/cv_ABf${s}_v5 runs/cv_ABfo$k $k $F
done; date; echo QSET_MODELS_DONE
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
pred() { pre=$1; name=$2; wd=$3; shift 3; [ -f submission_${pre}${name}_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack "$@" --cnn-ckpt runs/v5_policy/best.pt --workdir $wd --skip-kata --profiles $P --profiles2 --agg qset --prior-target natural --agg-prefix $pre --out submission_${pre}${name}.csv 2>&1 | grep -E 'pipelines|wrote|Error' | cut -c1-200; }
for pre in qset qsetN; do pred $pre C3 data_proc/test_feats $SC3; pred $pre C3b data_proc/test_feats2 $SC3; pred $pre C1 data_proc/test_feats $SC1; pred $pre F data_proc/test_featsF $SF; done; date
G="submission_agg_gbmOC3_probs.npz submission_agg_gbmONC3_probs.npz submission_agg_gbmOC3b_probs.npz submission_agg_gbmONC3b_probs.npz submission_agg_gbmOC1_probs.npz submission_agg_gbmONC1_probs.npz submission_agg_gbmOF_probs.npz submission_agg_gbmONF_probs.npz"
Q="submission_qsetC3_probs.npz submission_qsetNC3_probs.npz submission_qsetC3b_probs.npz submission_qsetNC3b_probs.npz submission_qsetC1_probs.npz submission_qsetNC1_probs.npz submission_qsetF_probs.npz submission_qsetNF_probs.npz"
WG=$($PY -I -c "print((1 - $W) / 8)"); WQ=$($PY -I -c "print($W / 8)")
$PY -I src/blend_subs.py --probs $G $Q --weights $WG $WG $WG $WG $WG $WG $WG $WG $WQ $WQ $WQ $WQ $WQ $WQ $WQ $WQ --tests $T --stack runs/cv_AB_v5 --out $OUT | grep -v uniform
$PY -I experiments/diff_subs.py submission_c3x.csv $OUT | cut -c1-120; date; echo QSET_SUB_DONE
