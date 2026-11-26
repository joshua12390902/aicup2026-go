#!/bin/bash
# 2026-11-19 P4 pilot C, fold 0, version 2 (PLAN 21:27, 21:5x; MD_FAST=1 = faster training step, same mathematics): the larger network again with half the learning rate (m2B at 1e-3 diverged in epoch 7). Do not edit while it runs.
# arg 1 = pid of the m2E training; starts when it has ended (28.2 GB: fits next to m1E or one fusion, not next to another m2-sized training).
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"; D=data_proc/exp/idnet; PE=$1
fuse() { tag=$1; for try in 1 2 3; do MID=$2 MID_TTA=$3 $PY experiments/idnet_nbfuse.py $tag t2:384:6,t5 1.25 0 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_${tag}_f0.out; [ -f $D/oid_${tag}_f0.npz ] && break; echo "fusion $tag: attempt $try failed"; sleep 120; done; grep "fusion (half\|unseen target" runs/idnet_nbfuse_${tag}_f0.out | cut -c1-330; }
yard() { out=$1; shift; F=""; for t in "$@"; do [ -f $D/oid_${t%%:*}_f0.npz ] && F="$F $D/oid_${t%%:*}_f0.npz:${t##*:}"; done; THREADS=4 $PY experiments/diag_1115/chan_value_cond3.py $D/oid_t25nbm1L2Lt4_f0.npz:m1L2L $F > $out 2>&1; grep -v Warning $out | cut -c1-400; }
date; echo "waiting for the m2E training (pid $PE)"; while kill -0 $PE 2>/dev/null; do sleep 60; done; sleep 30; date
MD_FAST=1 MD_LR=5e-4 MD_D=512 MD_LAYERS=8 MD_HID=1408 MD_K=96 $PY experiments/midnet2.py m2B5 40 0 > runs/midnet2_m2B5_f0.out 2>&1 & pB=$!
# watchdog: from epoch 8 on, a held-out top-1 below 0.05 means the training has diverged again -> stop it and free the GPU
while kill -0 $pB 2>/dev/null; do sleep 120
  bad=$(grep "top-1" runs/midnet2_m2B5_f0.out | tail -n 1 | sed -n 's/.*epoch \([0-9]*\)\/.*top-1 \([0-9.]*\) .*/\1 \2/p' | awk '$1 >= 8 && $2 < 0.05 {print 1}')
  [ "$bad" = 1 ] && { kill $pB; date; echo "*** m2B5 diverged; stopped ***"; grep "top-1" runs/midnet2_m2B5_f0.out | tail -n 3 | cut -c1-150; echo P4C_EVAL_DONE; exit 1; }
done
date; grep "epoch 40/40\|done" runs/midnet2_m2B5_f0.out | cut -c1-200; [ -f $D/m2B5_fold0.pt ] || { echo "*** m2B5 failed ***"; echo P4C_EVAL_DONE; exit 1; }
until grep -q P4B_EVAL_DONE runs/queue_p4v2.out; do sleep 60; done
fuse t25nbm1L2B5t4 m1L,m2B5 4; fuse t25nbm1L2L2B5t4 m1L,m2L,m2B5 4; [ -f $D/m2W_fold0.pt ] && fuse t25nbm1L2W2B5t4 m1L,m2W,m2B5 4
yard runs/chan_value_cond3_f0_p4c.out t25nbm1L2B5t4:m1L2B5 t25nbm1L2L2B5t4:m1L2L2B5 t25nbm1L2W2B5t4:m1L2W2B5 t25nbm1L2Wt4:m1L2W t25nbm1L2Et4:m1L2E
date; echo P4C_EVAL_DONE
