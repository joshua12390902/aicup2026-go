#!/bin/bash
# E26 production build (2026-11-11): as experiments/chain_info_sub.sh (question models WITH the info features of src/qfeat.py), but every training question is drawn
# from games of ONE colour (--same-colour; the test questions are single-colour). New prefixes, nothing existing is touched:
#   agg_gbmIS / agg_gbmISN (question GBMs), qsetIS / qsetISN (set models), with MT=1 also qsetISM / qsetISMN.
# The candidate of E26 averages them with the mixed-colour-trained info models (S-mix): experiments/make_blend_info.py OUT 1.0 smix.
# Three workers share the 20 pipelines.     bash experiments/chain_infoS_sub.sh [MT=0]
MT=${1:-0}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; TC1="$A data_proc/kata_gamesC1.pkl"; TC3="$TC1 data_proc/kata_gamesC2.pkl data_proc/kata_gamesC3.pkl"; TD1="$TC3 data_proc/kata_gamesD1.pkl"; F=data_proc/kata_gamesF.pkl
fit() { cv=$1; ch=$2; k=$3; shift 3
  [ -f $cv/agg_gbmIS_s4.txt ] || nice $PY -I src/fit_agg_gbm.py $cv --table "$@" --seed $k --no-check --chan $ch --extras --info --threads 4 --same-colour --out-prefix agg_gbmIS 2>&1 | tail -n 1 | cut -c1-100
  [ -f $cv/agg_gbmISN_s4.txt ] || nice $PY -I src/fit_agg_gbm.py $cv --table "$@" --seed $k --no-check --chan $ch --extras --info --threads 4 --nset 5,10,15,20 --same-colour --out-prefix agg_gbmISN 2>&1 | tail -n 1 | cut -c1-100
  [ -f $cv/qsetIS_meta.json ] || $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --info --same-colour --out-prefix qsetIS 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  [ -f $cv/qsetISN_meta.json ] || $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --info --nset 5,10,15,20 --same-colour --out-prefix qsetISN 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  if [ "$MT" = 1 ]; then
    [ -f $cv/qsetISM_meta.json ] || $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --mt --info --same-colour --out-prefix qsetISM 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
    [ -f $cv/qsetISMN_meta.json ] || $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --mt --info --nset 5,10,15,20 --same-colour --out-prefix qsetISMN 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  fi; }
worker() { for k in "$@"; do s=$([ $k = 0 ] && echo "" || echo r$k)
  fit runs/cv_ABD1d${k}_v5 runs/cv_ABD1o$k $k $TD1; fit runs/cv_ABC3d${k}_v5 runs/cv_ABC3o$k $k $TC3; fit runs/cv_ABC1d${k}_v5 runs/cv_ABC1o$k $k $TC1; fit runs/cv_ABf${s}_v5 runs/cv_ABfo$k $k $F; echo "pipeline set $k done $(date +%H:%M)"; done; }
worker 0 3 & worker 1 4 & worker 2 & wait; date; echo INFOS_MODELS_DONE
SD1=""; SC3=""; SC1=""; SF=""; for k in 0 1 2 3 4; do s=$([ $k = 0 ] && echo "" || echo r$k); SD1="$SD1 runs/cv_ABD1d${k}_v5"; SC3="$SC3 runs/cv_ABC3d${k}_v5"; SC1="$SC1 runs/cv_ABC1d${k}_v5"; SF="$SF runs/cv_ABf${s}_v5"; done
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
pred() { agg=$1; pre=$2; name=$3; wd=$4; shift 4; [ -f submission_${pre}${name}_probs.npz ] || nice $PY -I src/predict_stack.py --tests $T --stack "$@" --cnn-ckpt runs/v5_policy/best.pt --workdir $wd --skip-kata --profiles $P --profiles2 --agg $agg --prior-target natural --agg-prefix $pre --out submission_${pre}${name}.csv 2>&1 | grep -E 'pipelines|wrote|Error' | cut -c1-200; }
group() { agg=$1; pre=$2; pred $agg $pre D1 data_proc/test_feats $SD1; pred $agg $pre D1b data_proc/test_feats2 $SD1; pred $agg $pre C3 data_proc/test_feats $SC3; pred $agg $pre C3b data_proc/test_feats2 $SC3; pred $agg $pre C1 data_proc/test_feats $SC1; pred $agg $pre F data_proc/test_featsF $SF; }
group gbm_pool agg_gbmIS & group gbm_pool agg_gbmISN & group qset qsetIS & group qset qsetISN & wait
if [ "$MT" = 1 ]; then group qset qsetISM & group qset qsetISMN & wait; fi
date; echo INFOS_PRED_DONE
