#!/bin/bash
# 2026-11-18: when the 40-epoch pilot m2L (fold 0) is done: fold-0 fusions (swap with fixed parameters; m2L instead of m2; m2L next to m2) and the two yardsticks
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"; D=data_proc/exp/idnet
until grep -q "^done" runs/midnet2_m2L_f0.out; do sleep 60; done; date
fuse() { tag=$1; shift; [ -f $D/oid_${tag}_f0.npz ] && { echo "$tag exists"; return 0; }
  for try in 1 2 3; do env "$@" MID_TTA=4 $PY experiments/idnet_nbfuse.py $tag t2:384:6,t5 1.25 0 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_${tag}_f0.out; [ -f $D/oid_${tag}_f0.npz ] && break; echo "fusion $tag: attempt $try failed ($(tail -n 1 runs/idnet_nbfuse_${tag}_f0.out | cut -c1-160))"; sleep 120; done
  grep "fusion\|unseen\|largest" runs/idnet_nbfuse_${tag}_f0.out | cut -c1-700; }
fuse t25nbm12sLt4 MID=m1,m2 MID_SWAP=m2:m2L
fuse t25nbm12Lt4 MID=m1,m2L
fuse t25nbm122Lt4 MID=m1,m2,m2L
date; echo FUSE_P2_DONE
THREADS=4 $PY experiments/diag_1115/chan_value_cond3.py $D/oid_t25nbm12t4_f0.npz:m12 $D/oid_t25nbm12Lt4_f0.npz:m12L $D/oid_t25nbm122Lt4_f0.npz:m122L $D/oid_t25nbm1x60t4_f0.npz:m1x60 > runs/chan_value_cond3_f0_m12L.out 2>&1; grep -v Warning runs/chan_value_cond3_f0_m12L.out | cut -c1-400
THREADS=4 $PY experiments/diag_1118/fixed_downstream.py $D/oid_t25nbm12t4_f0.npz:m12 $D/oid_t25nbm12sx60t4_f0.npz:swap_x60 $D/oid_t25nbm12sLt4_f0.npz:swap_L > runs/fixed_downstream_f0.out 2>&1; grep -v Warning runs/fixed_downstream_f0.out | cut -c1-500
date; echo P2_EVAL_DONE
