#!/bin/bash
# 2026-11-11 (relaxed adoption rule): the D2 group (40 analysed games per player) for the info candidate - question GBMs and set models WITH the info features
# (agg_gbmI / agg_gbmIN, qsetI / qsetIN) for the five D2 pipelines and their test predictions on both test extractions. New files only.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
TD2="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl data_proc/kata_gamesC1.pkl data_proc/kata_gamesC2.pkl data_proc/kata_gamesC3.pkl data_proc/kata_gamesD1.pkl data_proc/kata_gamesD2.pkl"
fit() { cv=$1; ch=$2; k=$3
  [ -f $cv/agg_gbmI_s4.txt ] || nice $PY -I src/fit_agg_gbm.py $cv --table $TD2 --seed $k --no-check --chan $ch --extras --info --threads 4 --out-prefix agg_gbmI 2>&1 | tail -n 1 | cut -c1-100
  [ -f $cv/agg_gbmIN_s4.txt ] || nice $PY -I src/fit_agg_gbm.py $cv --table $TD2 --seed $k --no-check --chan $ch --extras --info --threads 4 --nset 5,10,15,20 --out-prefix agg_gbmIN 2>&1 | tail -n 1 | cut -c1-100
  [ -f $cv/qsetI_meta.json ] || $PY -I src/fit_qset.py $cv --table $TD2 --chan $ch --seeds 5 --seed $k --info --out-prefix qsetI 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  [ -f $cv/qsetIN_meta.json ] || $PY -I src/fit_qset.py $cv --table $TD2 --chan $ch --seeds 5 --seed $k --info --nset 5,10,15,20 --out-prefix qsetIN 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160; }
worker() { for k in "$@"; do fit runs/cv_ABD2d${k}_v5 runs/cv_ABD2o$k $k; done; }
worker 0 3 & worker 1 4 & worker 2 & wait; date; echo INFO_D2_MODELS_DONE
S=""; for k in 0 1 2 3 4; do S="$S runs/cv_ABD2d${k}_v5"; done
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
pred() { agg=$1; pre=$2; name=$3; wd=$4; [ -f submission_${pre}${name}_probs.npz ] || nice $PY -I src/predict_stack.py --tests $T --stack $S --cnn-ckpt runs/v5_policy/best.pt --workdir $wd --skip-kata --profiles $P --profiles2 --agg $agg --prior-target natural --agg-prefix $pre --out submission_${pre}${name}.csv 2>&1 | grep -E 'pipelines|wrote|Error' | cut -c1-200; }
group() { pred $1 $2 D2 data_proc/test_feats; pred $1 $2 D2b data_proc/test_feats2; }
group gbm_pool agg_gbmI & group gbm_pool agg_gbmIN & group qset qsetI & group qset qsetIN & wait; date; echo INFO_D2_PRED_DONE
