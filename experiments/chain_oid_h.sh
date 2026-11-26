#!/bin/bash
# E29: harness stage for a new identity network (general version of chain_oid_t2h.sh; review 2026-11-15: the XTAG is derived from the channel tag and the script
# refuses to start if caches or channel dirs of that tag already exist - the harness caches are keyed by XTAG only).
# Waits for the 5 folds of TAG, extracts the features (idnet_feats.py; architecture from <TAG>_spec.json), builds the channel for the harness groups
# (with rank profiles unless PROFILE=0), runs the three single-colour evaluations in parallel and prints the paired comparison with the reference XTAG.
#   bash experiments/chain_oid_h.sh TAG OUTTAG [REFX=oid2p] [PROFILE=1]        e.g.  bash experiments/chain_oid_h.sh t5 t5w oid2p 1  ->  channel tag t5wp, XTAG oid_t5wp
TAG=$1; OT=$2; REFX=${3:-oid2p}; PROF=${4:-1}; [ -n "$TAG" ] && [ -n "$OT" ] || { echo "usage: chain_oid_h.sh TAG OUTTAG [REFX] [PROFILE]"; exit 1; }
CT=$OT$([ "$PROF" = 1 ] && echo p || echo ""); XT=oid_$CT; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; D=data_proc/exp/idnet; date
if compgen -G "data_proc/exp/qbig/*x${XT}k*" > /dev/null || compgen -G "runs/cv_AB*oid${CT}[0-9]" > /dev/null || [ -e $D/oidstack_$CT.npz ]; then echo "*** caches or channel dirs of $XT / $CT already exist: choose another OUTTAG ***"; exit 1; fi   # review 2026-11-16: the earlier 'ls a b c &&' refused only when ALL three kinds existed
until [ -f $D/${TAG}_fold4.pt ] && [ -f $D/oid_${TAG}_f4.npz ]; do sleep 30; done; date; echo "identity network $TAG: all folds present"
[ -f $D/oid_$OT.npz ] || $PY -I experiments/idnet_feats.py $OT $TAG 2>&1 | grep -v "Warning\|s.enc" | tail -n 7 | cut -c1-400
[ -f $D/oid_$OT.npz ] || { echo "*** feature extraction failed ***"; exit 1; }
OID_PROFILE=$PROF OMP_NUM_THREADS=6 $PY -I experiments/oid_stack.py $D/oid_$OT.npz $CT D2,D1 0,1 > runs/oid_stack_h_$CT.out 2>&1; rc=$?; grep -v Warning runs/oid_stack_h_$CT.out | grep "alone\|test games\|rank profiles\|Error" | cut -c1-300
[ $rc = 0 ] && [ -f runs/cv_ABD1oid${CT}1/oof.npz ] || { echo "*** channel build failed (exit status $rc) ***"; exit 1; }; date; echo OID_H_CHANNEL_DONE
h() { XCH=$1 XTAG=$XT nice $PY -I experiments/qset_big.py $2 $3 es $4 $4 > runs/${XT}_$4_es_s$2k$3.out 2>&1; }
h runs/cv_ABD2oid${CT}0 0 0 D2 & p1=$!; h runs/cv_ABD1oid${CT}0 0 0 D1 & p2=$!; h runs/cv_ABD2oid${CT}1 1 1 D2 & p3=$!; fail=0; for p in $p1 $p2 $p3; do wait $p || fail=1; done; date
[ $fail = 0 ] || { echo "*** an evaluation failed: see runs/${XT}_*_es_s*.out ***"; exit 1; }; echo OID_H_HARNESS_DONE
for c in "$XT $REFX" "$XT -"; do $PY -I experiments/oid_cmp.py $c 2>&1 | grep "channel \"\|^==\|d1q form\|GBM \|set \|Error\|Traceback" | cut -c1-330; done; date; echo OID_H_ALL_DONE
