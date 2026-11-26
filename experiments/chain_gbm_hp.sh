#!/bin/bash
# Question-GBM hyper-parameter arms on the m12r channel (2026-11-18; PLAN 11:55). The set caches are copied from the m12r arm, so only the GBMs are trained (CPU).
#   bash runs/chain_gbm_hp.sh "D2 0 0" G1:num_leaves=7 G2:num_leaves=31,min_data_in_leaf=40 ...      (run a COPY under runs/; at most 3 arms at a time: 4 threads each)
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; O=data_proc/exp/qbig; EV=$1; shift; set -- $EV "$@"; tp=$1; seed=$2; K=$3; shift 3; date
P=(); n=0
for a in "$@"; do tag=${a%%:*}; prm=${a#*:}
  for f in set setN; do s=${f}_${tp}xoid_m12rk${K}_q${seed}esR${tp}.npy; d=${f}_${tp}xoid_m12r${tag}k${K}_q${seed}esR${tp}.npy; [ -e $O/$d ] || cp $O/$s $O/$d; done
  (CUDA_VISIBLE_DEVICES=0 GBMP=$prm XTAG=oid_m12r$tag XCH=runs/cv_AB${tp}oidm12r${K} nice $PY -I experiments/qset_big.py $seed $K es $tp $tp > runs/gbmhp_${tag}_${tp}_s${seed}k${K}.out 2>&1 || echo "*** $tag failed ***") & P+=($!); n=$((n+1))
  if [ $((n % 3)) = 0 ]; then wait; fi
done; wait; date; echo GBMHP_DONE
