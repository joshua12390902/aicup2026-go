#!/bin/bash
# E29 production build (2026-11-15): question GBMs and set models WITH the opponent-identity channel (experiments/idnet.py -> experiments/oid_stack.py ->
# pseudo first-level runs runs/cv_AB<GROUP>oid<OIDTAG><K> with oof.npz / test.npz / meta.json) for every pipeline of the production blend, under NEW prefixes -
# the existing models and probability files are not touched:
#   agg_gbm<PFX> / agg_gbm<PFX>N (question GBMs; recipes of agg_gbmO / agg_gbmON + --xch), qset<PFX> / qset<PFX>N (set models; recipes of qset / qsetN + --xch).
# Then the test predictions (src/predict_stack.py on the features already extracted; D1 and C3 on both test extractions, C1, fixed symmetry) and the blend
# (experiments/make_blend_info.py, the d1q form).  Three workers share the 20 pipelines.
#   bash experiments/chain_oid_sub.sh [OIDTAG=t0] [PFX=Y] [OUT=submission_d1qy.csv]
# Before: python experiments/oid_stack.py data_proc/exp/idnet/oid_<OIDTAG>.npz <OIDTAG> D1,C3,C1,F 0,1,2,3,4
OT=${1:-t0}; PFX=${2:-Y}; OUT=${3:-submission_d1qy.csv}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
GP=agg_gbm$PFX; SP=qset$PFX
# guards (review 2026-11-15): every step below is skip-if-exists, so models under these prefixes must belong to THIS channel tag, and an existing output is not rewritten
for m in runs/cv_AB*_v5/${GP}_meta.json runs/cv_AB*_v5/${GP}N_meta.json runs/cv_AB*_v5/${SP}_meta.json runs/cv_AB*_v5/${SP}N_meta.json; do
  [ -f "$m" ] && ! grep -q "oid${OT}[0-9]\"" "$m" && { echo "*** $m was fitted with another channel than oid$OT: choose another PFX ***"; exit 1; }
done
[ -f "$OUT" ] && [ "$FORCE" != 1 ] && { echo "*** $OUT exists (FORCE=1 to rebuild the blend) ***"; exit 1; }
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; TC1="$A data_proc/kata_gamesC1.pkl"; TC3="$TC1 data_proc/kata_gamesC2.pkl data_proc/kata_gamesC3.pkl"; TD1="$TC3 data_proc/kata_gamesD1.pkl"; F=data_proc/kata_gamesF.pkl
fit() { cv=$1; ch=$2; x=$3; k=$4; shift 4; [ -f $x/test.npz ] || { echo "*** $x/test.npz missing ***"; return; }
  [ -f $cv/${GP}_s4.txt ] || nice $PY -I src/fit_agg_gbm.py $cv --table "$@" --seed $k --no-check --chan $ch --extras --xch $x --threads 4 --out-prefix $GP 2>&1 | tail -n 1 | cut -c1-100
  [ -f $cv/${GP}N_s4.txt ] || nice $PY -I src/fit_agg_gbm.py $cv --table "$@" --seed $k --no-check --chan $ch --extras --xch $x --threads 4 --nset 5,10,15,20 --out-prefix ${GP}N 2>&1 | tail -n 1 | cut -c1-100
  [ -f $cv/${SP}_meta.json ] || $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --xch $x --out-prefix $SP 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  [ -f $cv/${SP}N_meta.json ] || $PY -I src/fit_qset.py $cv --table "$@" --chan $ch --seeds 5 --seed $k --xch $x --nset 5,10,15,20 --out-prefix ${SP}N 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160; }
worker() { for k in "$@"; do s=$([ $k = 0 ] && echo "" || echo r$k)
  fit runs/cv_ABD1d${k}_v5 runs/cv_ABD1o$k runs/cv_ABD1oid$OT$k $k $TD1; fit runs/cv_ABC3d${k}_v5 runs/cv_ABC3o$k runs/cv_ABC3oid$OT$k $k $TC3; fit runs/cv_ABC1d${k}_v5 runs/cv_ABC1o$k runs/cv_ABC1oid$OT$k $k $TC1; fit runs/cv_ABf${s}_v5 runs/cv_ABfo$k runs/cv_ABfoid$OT$k $k $F; echo "pipeline set $k done $(date +%H:%M)"; done; }
worker 0 3 & worker 1 4 & worker 2 & wait; date; echo OID_MODELS_DONE
SD1=""; SC3=""; SC1=""; SF=""; for k in 0 1 2 3 4; do s=$([ $k = 0 ] && echo "" || echo r$k); SD1="$SD1 runs/cv_ABD1d${k}_v5"; SC3="$SC3 runs/cv_ABC3d${k}_v5"; SC1="$SC1 runs/cv_ABC1d${k}_v5"; SF="$SF runs/cv_ABf${s}_v5"; done
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
pred() { agg=$1; pre=$2; name=$3; wd=$4; shift 4; [ -f submission_${pre}${name}_probs.npz ] || nice $PY -I src/predict_stack.py --tests $T --stack "$@" --cnn-ckpt runs/v5_policy/best.pt --workdir $wd --skip-kata --profiles $P --profiles2 --agg $agg --prior-target natural --agg-prefix $pre --out submission_${pre}${name}.csv 2>&1 | grep -E 'pipelines|wrote|Error' | cut -c1-200; }
group() { agg=$1; pre=$2; pred $agg $pre D1 data_proc/test_feats $SD1; pred $agg $pre D1b data_proc/test_feats2 $SD1; pred $agg $pre C3 data_proc/test_feats $SC3; pred $agg $pre C3b data_proc/test_feats2 $SC3; pred $agg $pre C1 data_proc/test_feats $SC1; pred $agg $pre F data_proc/test_featsF $SF; }
group gbm_pool $GP & group gbm_pool ${GP}N & group qset $SP & group qset ${SP}N & wait
date; echo OID_PRED_DONE
$PY -I experiments/make_blend_info.py $OUT D1:2,C3:1,C1:1,F:1 $GP,${GP}N $SP,${SP}N 2>&1 | cut -c1-260
date; echo OID_BLEND_DONE
