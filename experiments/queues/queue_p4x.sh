#!/bin/bash
# 2026-11-20 P4 pilot X, fold 0 (PLAN 03:27 pre-registration): a third learning-rate cycle, m2X = m2W weights + 40 more epochs. Starts after pilot C's fusions. Do not edit while it runs.
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"; D=data_proc/exp/idnet
until grep -q P4C_EVAL_DONE runs/queue_p4c.out 2>/dev/null; do sleep 60; done; date
bash runs/queue_wr.sh m2X m2W "0" || { echo "*** m2X failed ***"; echo P4X_EVAL_DONE; exit 1; }
tag=t25nbm1L2Xt4; for try in 1 2 3 4 5; do MID=m1L,m2X MID_TTA=4 $PY experiments/idnet_nbfuse.py $tag t2:384:6,t5 1.25 0 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_${tag}_f0.out; [ -f $D/oid_${tag}_f0.npz ] && break; echo "fusion $tag: attempt $try failed"; sleep 300; done; grep "fusion (half\|unseen target" runs/idnet_nbfuse_${tag}_f0.out | cut -c1-330
THREADS=4 $PY experiments/diag_1115/chan_value_cond3.py $D/oid_t25nbm1L2Wt4_f0.npz:m1L2W $D/oid_${tag}_f0.npz:m1L2X $D/oid_t25nbm1L2Et4_f0.npz:m1L2E > runs/chan_value_cond3_f0_p4x.out 2>&1; grep -v Warning runs/chan_value_cond3_f0_p4x.out | cut -c1-400
date; echo P4X_EVAL_DONE
