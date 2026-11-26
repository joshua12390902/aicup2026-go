#!/bin/bash
# E29, second identity network (t2), harness stage (2026-11-15 afternoon; replaces the automatic production step of chain_oid_t2.sh): wait for the last fold,
# extract the features (per-network test summaries and top-5 lists), build the PLAIN channel (tag t2w) and the channel WITH RANK PROFILES (tag t2wp) for the
# harness groups, run the three single-colour evaluations for both (XTAG oid2 / oid2p; three runs at a time) and print the paired comparisons.
# The production chain for the winner is started by hand afterwards (experiments/chain_oid_sub.sh <tag> <prefix> <out>).
#   bash experiments/chain_oid_t2h.sh [TAG=t2] [SPEC=t2:384:6] [OUTTAG=t2w]
TAG=${1:-t2}; SPEC=${2:-t2:384:6}; OT=${3:-t2w}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; D=data_proc/exp/idnet; date
until [ -f $D/${TAG}_fold4.pt ] && [ -f $D/oid_${TAG}_f4.npz ]; do sleep 30; done; date; echo "identity network $TAG: all folds present"
[ -f $D/oid_$OT.npz ] || $PY -I experiments/idnet_feats.py $OT $SPEC 2>&1 | grep -v "Warning\|s.enc" | tail -n 7 | cut -c1-400
[ -f $D/oid_$OT.npz ] || { echo "*** feature extraction failed ***"; exit 1; }
OMP_NUM_THREADS=6 $PY -I experiments/oid_stack.py $D/oid_$OT.npz $OT D2,D1 0,1 2>&1 | grep -v Warning | grep "alone\|test games" | cut -c1-260 &
OID_PROFILE=1 OMP_NUM_THREADS=6 $PY -I experiments/oid_stack.py $D/oid_$OT.npz ${OT}p D2,D1 0,1 2>&1 | grep -v Warning | grep "alone\|test games\|rank profiles" | cut -c1-300 &
wait; [ -f runs/cv_ABD1oid${OT}p1/oof.npz ] && [ -f runs/cv_ABD1oid${OT}1/oof.npz ] || { echo "*** channel build failed ***"; exit 1; }; date; echo OID_T2_CHANNELS_DONE
h() { XCH=$1 XTAG=$2 nice $PY -I experiments/qset_big.py $3 $4 es $5 $5 > runs/$2_$5_es_s$3k$4.out 2>&1; }
h runs/cv_ABD2oid${OT}0 oid2 0 0 D2 & h runs/cv_ABD2oid${OT}p0 oid2p 0 0 D2 & h runs/cv_ABD1oid${OT}0 oid2 0 0 D1 & wait; date
h runs/cv_ABD1oid${OT}p0 oid2p 0 0 D1 & h runs/cv_ABD2oid${OT}1 oid2 1 1 D2 & h runs/cv_ABD2oid${OT}p1 oid2p 1 1 D2 & wait; date; echo OID_T2_HARNESS_DONE
for c in "oid2 oid" "oid2p oid2" "oid2p oid" "oid2p -"; do $PY -I experiments/oid_cmp.py $c 2>&1 | grep "channel\|==\|d1q form\|GBM \|set " | cut -c1-330; done; date; echo OID_T2H_ALL_DONE
