#!/bin/bash
# E33 (2026-11-15): the D2 group (40 analysed games per player) WITH the opponent-identity channel, for the blend "production weights + D2:1"
# (validated on a second question seed: experiments/blend_xch_cmp.py 1 D2). Question GBMs and set models of the five D2 pipelines under the prefixes of
# experiments/chain_oid_sub.sh (agg_gbm<PFX> / agg_gbm<PFX>N, qset<PFX> / qset<PFX>N; recipes of agg_gbmO / agg_gbmON / qset / qsetN + --xch) and their test
# predictions on both test extractions (files submission_<prefix>D2 / D2b _probs.npz). New files only; every step is skip-if-exists.
#   bash experiments/chain_oid_sub_d2.sh [OIDTAG=t25wp] [PFX=W]
# Before: python experiments/oid_stack.py data_proc/exp/idnet/oid_<...>.npz <OIDTAG> D2 0,1,2,3,4
# After (with the other groups of chain_oid_sub.sh): python experiments/make_blend_info.py OUT D2:1,D1:2,C3:1,C1:1,F:1 agg_gbm<PFX>,agg_gbm<PFX>N qset<PFX>,qset<PFX>N
OT=${1:-t25wp}; PFX=${2:-W}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
GP=agg_gbm$PFX; SP=qset$PFX
# guards (review 2026-11-15 night): the prefix must belong to THIS channel tag in EVERY group (the blend mixes the D2 files with the files of the other groups of
# the same prefix), and the other groups must exist already (run chain_oid_sub.sh OIDTAG PFX first)
for m in runs/cv_AB*_v5/${GP}_meta.json runs/cv_AB*_v5/${GP}N_meta.json runs/cv_AB*_v5/${SP}_meta.json runs/cv_AB*_v5/${SP}N_meta.json; do
  [ -f "$m" ] && ! grep -q "oid${OT}[0-9]\"" "$m" && { echo "*** $m was fitted with another channel than oid$OT: choose another PFX ***"; exit 1; }
done
[ -f runs/cv_ABD1d0_v5/${SP}N_meta.json ] || { echo "*** the other groups of prefix $PFX are not built: run chain_oid_sub.sh $OT $PFX first ***"; exit 1; }
TD2="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl data_proc/kata_gamesC1.pkl data_proc/kata_gamesC2.pkl data_proc/kata_gamesC3.pkl data_proc/kata_gamesD1.pkl data_proc/kata_gamesD2.pkl"
fit() { cv=$1; ch=$2; x=$3; k=$4; [ -f $x/test.npz ] || { echo "*** $x/test.npz missing ***"; return; }
  [ -f $cv/${GP}_s4.txt ] || nice $PY -I src/fit_agg_gbm.py $cv --table $TD2 --seed $k --no-check --chan $ch --extras --xch $x --threads 4 --out-prefix $GP 2>&1 | tail -n 1 | cut -c1-100
  [ -f $cv/${GP}N_s4.txt ] || nice $PY -I src/fit_agg_gbm.py $cv --table $TD2 --seed $k --no-check --chan $ch --extras --xch $x --threads 4 --nset 5,10,15,20 --out-prefix ${GP}N 2>&1 | tail -n 1 | cut -c1-100
  [ -f $cv/${SP}_meta.json ] || $PY -I src/fit_qset.py $cv --table $TD2 --chan $ch --seeds 5 --seed $k --xch $x --out-prefix $SP 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  [ -f $cv/${SP}N_meta.json ] || $PY -I src/fit_qset.py $cv --table $TD2 --chan $ch --seeds 5 --seed $k --xch $x --nset 5,10,15,20 --out-prefix ${SP}N 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160; }
worker() { for k in "$@"; do fit runs/cv_ABD2d${k}_v5 runs/cv_ABD2o$k runs/cv_ABD2oid$OT$k $k; echo "D2 pipeline $k done $(date +%H:%M)"; done; }
worker 0 3 & worker 1 4 & worker 2 & wait; date; echo OID_D2_MODELS_DONE
S=""; for k in 0 1 2 3 4; do S="$S runs/cv_ABD2d${k}_v5"; done
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
pred() { agg=$1; pre=$2; name=$3; wd=$4; [ -f submission_${pre}${name}_probs.npz ] || nice $PY -I src/predict_stack.py --tests $T --stack $S --cnn-ckpt runs/v5_policy/best.pt --workdir $wd --skip-kata --profiles $P --profiles2 --agg $agg --prior-target natural --agg-prefix $pre --out submission_${pre}${name}.csv 2>&1 | grep -E 'pipelines|wrote|Error' | cut -c1-200; }
group() { pred $1 $2 D2 data_proc/test_feats; pred $1 $2 D2b data_proc/test_feats2; }
group gbm_pool $GP & group gbm_pool ${GP}N & group qset $SP & group qset ${SP}N & wait; date; echo OID_D2_PRED_DONE
