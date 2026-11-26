#!/bin/bash
# Third set family of the production blend: the multi-task set model (src/qset_mt.py, fit_qset.py --mt; harness QLOSS=mt0, PLAN 2026-11-07
# 16:10) for every pipeline of the d1q blend (D1, C3, C1, fixed), two sets per pipeline like the others (qsetM: sizes 1-20; qsetMN: sizes
# 5/10/15/20), their test predictions on both extractions, and the blend  GBM family x (1 - W)  +  set family x W, where the set family is
# qset / qsetN x (1 - WM) + qsetM / qsetMN x WM, group weights GW (D1, C3, C1, F) as submission_d1q.csv:
#   bash experiments/chain_mt_sub.sh [W=0.5] [WM=0.5] [out=submission_d1qm.csv] ["2 1 1 1"]          output runs/chain_mt_sub.out
W=${1:-0.5}; WM=${2:-0.5}; OUT=${3:-submission_d1qm.csv}; GW=${4:-"2 1 1 1"}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; TC1="$A data_proc/kata_gamesC1.pkl"; TC3="$TC1 data_proc/kata_gamesC2.pkl data_proc/kata_gamesC3.pkl"; TD1="$TC3 data_proc/kata_gamesD1.pkl"; F=data_proc/kata_gamesF.pkl
fit() { cv=$1; ch=$2; k=$3; shift 3
  [ -f $cv/qsetM_meta.json ] || nice $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --mt --out-prefix qsetM 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  [ -f $cv/qsetMN_meta.json ] || nice $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --mt --nset 5,10,15,20 --out-prefix qsetMN 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160; }
SD1=""; SC3=""; SC1=""; SF=""
for k in 0 1 2 3 4; do s=$([ $k = 0 ] && echo "" || echo r$k); SD1="$SD1 runs/cv_ABD1d${k}_v5"; SC3="$SC3 runs/cv_ABC3d${k}_v5"; SC1="$SC1 runs/cv_ABC1d${k}_v5"; SF="$SF runs/cv_ABf${s}_v5"; done
for k in 0 1 2 3 4; do fit runs/cv_ABD1d${k}_v5 runs/cv_ABD1o$k $k $TD1; done; date; echo MT_D1_DONE
for k in 0 1 2 3 4; do fit runs/cv_ABC3d${k}_v5 runs/cv_ABC3o$k $k $TC3; done; date; echo MT_C3_DONE
for k in 0 1 2 3 4; do s=$([ $k = 0 ] && echo "" || echo r$k); fit runs/cv_ABC1d${k}_v5 runs/cv_ABC1o$k $k $TC1; fit runs/cv_ABf${s}_v5 runs/cv_ABfo$k $k $F; done; date; echo MT_MODELS_DONE
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
pred() { pre=$1; name=$2; wd=$3; shift 3; [ -f submission_${pre}${name}_probs.npz ] || nice $PY -I src/predict_stack.py --tests $T --stack "$@" --cnn-ckpt runs/v5_policy/best.pt --workdir $wd --skip-kata --profiles $P --profiles2 --agg qset --prior-target natural --agg-prefix $pre --out submission_${pre}${name}.csv 2>&1 | grep -E 'pipelines|Error|Traceback' | cut -c1-160; [ -f submission_${pre}${name}_probs.npz ] || { echo "*** predict_stack failed for ${pre}${name} ***"; exit 1; }; }   # exit check: review 2026-11-08
for pre in qsetM qsetMN; do pred $pre D1 data_proc/test_feats $SD1; pred $pre D1b data_proc/test_feats2 $SD1; pred $pre C3 data_proc/test_feats $SC3; pred $pre C3b data_proc/test_feats2 $SC3; pred $pre C1 data_proc/test_feats $SC1; pred $pre F data_proc/test_featsF $SF; done; date; echo MT_PRED_DONE
ARGS=$($PY -I - "$W" "$WM" $GW <<'PYEOF'
import sys
W, WM, gw = float(sys.argv[1]), float(sys.argv[2]), [float(v) for v in sys.argv[3:]]; files, wts = [], []
groups = [['D1', 'D1b'], ['C3', 'C3b'], ['C1'], ['F']]; assert len(gw) == len(groups)
for pres, wf in ((['agg_gbmO', 'agg_gbmON'], 1 - W), (['qset', 'qsetN'], W * (1 - WM)), (['qsetM', 'qsetMN'], W * WM)):
    for names, g in zip(groups, gw):
        fs = [f'submission_{p}{n}_probs.npz' for n in names for p in pres]; files += fs; wts += [wf * g / sum(gw) / len(fs)] * len(fs)
print('--probs', ' '.join(files), '--weights', ' '.join(f'{w:.6f}' for w in wts))
PYEOF
)
$PY -I src/blend_subs.py $ARGS --tests $T --stack runs/cv_AB_v5 --out $OUT | grep -v uniform
$PY -I experiments/diff_subs.py submission_d1q.csv $OUT | cut -c1-160; $PY -I experiments/diff_subs.py submission_d2q.csv $OUT | cut -c1-160; date; echo MT_SUB_DONE
