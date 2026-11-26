#!/bin/bash
# 2026-11-20 pilot Y, fold 0 (PLAN 16:xx pre-registration): a FOURTH learning-rate cycle, m2Y = m2X weights + 40 more epochs. Starts when the five folds of m2X are done
# (so it does not delay R8); the fold-0 fusion retries if the GPU is short of memory. Do not edit while it runs.
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"; D=data_proc/exp/idnet
for q in runs/queue_wr_m2X_13.out runs/queue_wr_m2X_24.out; do until grep -q "WR_DONE\|\*\*\*" $q 2>/dev/null; do sleep 60; done; done; date
bash runs/queue_wr.sh m2Y m2X "0" || { echo "*** m2Y failed ***"; echo P4Y_EVAL_DONE; exit 1; }
tag=t25nbm1L2Yt4; for try in 1 2 3 4 5 6; do MID=m1L,m2Y MID_TTA=4 $PY experiments/idnet_nbfuse.py $tag t2:384:6,t5 1.25 0 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_${tag}_f0.out; [ -f $D/oid_${tag}_f0.npz ] && break; echo "fusion $tag: attempt $try failed"; sleep 300; done; grep "fusion (half\|unseen target" runs/idnet_nbfuse_${tag}_f0.out | cut -c1-330
THREADS=4 $PY experiments/diag_1115/chan_value_cond3.py $D/oid_t25nbm1L2Xt4_f0.npz:m1L2X $D/oid_${tag}_f0.npz:m1L2Y $D/oid_t25nbm1L2Wt4_f0.npz:m1L2W > runs/chan_value_cond3_f0_p4y.out 2>&1; grep -v Warning runs/chan_value_cond3_f0_p4y.out | cut -c1-400
date; echo P4Y_EVAL_DONE
