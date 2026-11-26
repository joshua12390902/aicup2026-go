#!/bin/bash
# E29, second identity network (t2: 384 wide, 6 layers, 40 epochs; experiments/idnet2.py per fold): wait for the last fold, extract the features without the EM prior
# (experiments/idnet_feats.py; per-network test summaries), build the channel for every pipeline (experiments/oid_stack.py), then in parallel
#   - the production chain with new prefixes (experiments/chain_oid_sub.sh t2w Z submission_d1qz.csv)
#   - the three single-colour harness evaluations, one after another (XTAG=oid2), and the paired comparison with the first channel (experiments/oid_cmp.py oid2 oid)
# Pre-registered (PLAN 2026-11-15 08:50): adopt the new channel if the pooled paired gain of the d1q form over the first channel is positive with a CI excluding 0.
#   bash experiments/chain_oid_t2.sh [TAG=t2] [SPEC=t2:384:6] [OUTTAG=t2w] [PFX=Z] [OUT=submission_d1qz.csv] [XTAG=oid2]
TAG=${1:-t2}; SPEC=${2:-t2:384:6}; OT=${3:-t2w}; PFX=${4:-Z}; OUT=${5:-submission_d1qz.csv}; XT=${6:-oid2}
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; D=data_proc/exp/idnet; date
until [ -f $D/${TAG}_fold4.pt ] && [ -f $D/oid_${TAG}_f4.npz ]; do sleep 30; done; date; echo "identity network $TAG: all folds present"
[ -f $D/oid_$OT.npz ] || $PY -I experiments/idnet_feats.py $OT $SPEC 2>&1 | grep -v "Warning\|s.enc" | tail -n 7 | cut -c1-400
[ -f $D/oid_$OT.npz ] || { echo "*** feature extraction failed ***"; exit 1; }
OMP_NUM_THREADS=6 $PY -I experiments/oid_stack.py $D/oid_$OT.npz $OT D2,D1,C3,C1,F 0,1,2,3,4 2>&1 | grep -v Warning | grep -v "^runs/cv_AB" | cut -c1-260
[ -f runs/cv_ABfoid${OT}4/test.npz ] || { echo "*** channel build failed ***"; exit 1; }
date; echo OID_T2_CHANNEL_DONE
( bash experiments/chain_oid_sub.sh $OT $PFX $OUT > runs/chain_oid_sub_$OT.out 2>&1; $PY -I experiments/precheck_oid.py $OUT agg_gbm$PFX,agg_gbm${PFX}N qset$PFX,qset${PFX}N $D/oid_$OT.npz > runs/precheck_$OT.out 2>&1 ) &
XCH=runs/cv_ABD2oid${OT}0 XTAG=$XT nice $PY -I experiments/qset_big.py 0 0 es D2 D2 > runs/${XT}_D2_es_s0k0.out 2>&1
XCH=runs/cv_ABD1oid${OT}0 XTAG=$XT nice $PY -I experiments/qset_big.py 0 0 es D1 D1 > runs/${XT}_D1_es_s0k0.out 2>&1
XCH=runs/cv_ABD2oid${OT}1 XTAG=$XT nice $PY -I experiments/qset_big.py 1 1 es D2 D2 > runs/${XT}_D2_es_s1k1.out 2>&1
date; echo OID_T2_HARNESS_DONE
$PY -I experiments/oid_cmp.py $XT oid 2>&1 | cut -c1-330; $PY -I experiments/oid_cmp.py $XT - 2>&1 | tail -n 5 | cut -c1-330
wait; date; echo OID_T2_ALL_DONE; tail -n 22 runs/chain_oid_sub_$OT.out | cut -c1-260; cut -c1-300 runs/precheck_$OT.out | tail -n 9
