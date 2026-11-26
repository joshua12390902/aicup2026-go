#!/bin/bash
# R5 build (2026-11-17; PLAN 18:31): the multi-task set family (fit_qset.py --mt, the harness recipe QLOSS=mt0 MT_DROP=0) WITH the m12r channel for every
# pipeline of the R3 blend (D2, D1, C3, C1, F x 5), prefixes qsetUM (sizes 1..n) / qsetUMN (5/10/15/20); test predictions on the extractions used by R3;
# then the blend GBM .4 + set .3 + multi-task .3 (w_set .6 split equally between the two set families) -> submission_d1qu5.csv.
#   bash runs/chain_mt_final.sh > runs/chain_mt_final.out 2>&1      (run a COPY under runs/)
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True AICUP_GBM_BATCH=1; PY=${PYTHON:-python}; OT=m12r; SP=qsetUM; date
compgen -G "runs/cv_AB*_v5/${SP}*_meta.json" > /dev/null && { echo "*** models of prefix $SP exist already ***"; exit 1; }
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; TC1="$A data_proc/kata_gamesC1.pkl"; TC3="$TC1 data_proc/kata_gamesC2.pkl data_proc/kata_gamesC3.pkl"; TD1="$TC3 data_proc/kata_gamesD1.pkl"; TD2="$TD1 data_proc/kata_gamesD2.pkl"; F=data_proc/kata_gamesF.pkl
fit() { cv=$1; ch=$2; x=$3; k=$4; shift 4; [ -f $x/test.npz ] || { echo "*** $x/test.npz missing ***"; exit 1; }
  $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --xch $x --mt --out-prefix $SP 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --xch $x --mt --nset 5,10,15,20 --out-prefix ${SP}N 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160; }
worker() { for k in "$@"; do s=$([ $k = 0 ] && echo "" || echo r$k)
  fit runs/cv_ABD2d${k}_v5 runs/cv_ABD2o$k runs/cv_ABD2oid$OT$k $k $TD2; fit runs/cv_ABD1d${k}_v5 runs/cv_ABD1o$k runs/cv_ABD1oid$OT$k $k $TD1; fit runs/cv_ABC3d${k}_v5 runs/cv_ABC3o$k runs/cv_ABC3oid$OT$k $k $TC3
  fit runs/cv_ABC1d${k}_v5 runs/cv_ABC1o$k runs/cv_ABC1oid$OT$k $k $TC1; fit runs/cv_ABf${s}_v5 runs/cv_ABfo$k runs/cv_ABfoid$OT$k $k $F; echo "pipeline set $k done $(date +%H:%M)"; done; }
worker 0 3 & worker 1 4 & worker 2 & wait; date
n=$(ls runs/cv_AB*_v5/${SP}_meta.json runs/cv_AB*_v5/${SP}N_meta.json 2>/dev/null | wc -l); echo "$n of 50 model sets"; [ $n = 50 ] || { echo "*** model sets missing ***"; exit 1; }; echo MT_MODELS_DONE
SD2=""; SD1=""; SC3=""; SC1=""; SF=""; for k in 0 1 2 3 4; do s=$([ $k = 0 ] && echo "" || echo r$k); SD2="$SD2 runs/cv_ABD2d${k}_v5"; SD1="$SD1 runs/cv_ABD1d${k}_v5"; SC3="$SC3 runs/cv_ABC3d${k}_v5"; SC1="$SC1 runs/cv_ABC1d${k}_v5"; SF="$SF runs/cv_ABf${s}_v5"; done
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
pred() { pre=$1; name=$2; wd=$3; shift 3; [ -f submission_${pre}${name}_probs.npz ] || nice $PY -I src/predict_stack.py --tests $T --stack "$@" --cnn-ckpt runs/v5_policy/best.pt --workdir $wd --skip-kata --profiles $P --profiles2 --agg qset --prior-target natural --agg-prefix $pre --out submission_${pre}${name}.csv 2>&1 | grep -E 'pipelines|Error|Traceback' | cut -c1-200; [ -f submission_${pre}${name}_probs.npz ] || { echo "*** predict_stack failed for ${pre}${name} ***"; exit 1; }; }
group() { pre=$1; pred $pre D2 data_proc/test_feats $SD2; pred $pre D2b data_proc/test_feats2 $SD2; pred $pre D1 data_proc/test_feats $SD1; pred $pre D1b data_proc/test_feats2 $SD1; pred $pre C3 data_proc/test_feats $SC3; pred $pre C3b data_proc/test_feats2 $SC3; pred $pre C1 data_proc/test_feats $SC1; pred $pre F data_proc/test_featsF $SF; }
group $SP & p1=$!; group ${SP}N & p2=$!; wait $p1 && wait $p2 || { echo "*** predictions failed ***"; exit 1; }; date; echo MT_PRED_DONE
$PY -I experiments/make_blend_w3.py submission_d1qu5.csv D2:1,D1:2,C3:1,C1:1,F:1 agg_gbmU,agg_gbmUN qsetU,qsetUN ${SP},${SP}N 0.4 0.3 0.3 2>&1 | cut -c1-300; date; echo R5_DONE
