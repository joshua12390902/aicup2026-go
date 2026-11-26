#!/bin/bash
# 2026-11-19 P4 pilots, fold 0, version 2 (PLAN 16:59): takes over from the first queue after its first stage (m2B training, 8-symmetry fusion) had started.
# Adds m2W = warm restart: the m2L weights + one more 40-epoch learning-rate cycle (MD_INIT=m2L). Do not edit while it runs.
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"; D=data_proc/exp/idnet; PB=$1
M2="MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96"
fuse() { tag=$1; for try in 1 2 3; do MID=$2 MID_TTA=$3 $PY experiments/idnet_nbfuse.py $tag t2:384:6,t5 1.25 0 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_${tag}_f0.out; [ -f $D/oid_${tag}_f0.npz ] && break; echo "fusion $tag: attempt $try failed"; sleep 120; done; grep "fusion (half\|unseen target" runs/idnet_nbfuse_${tag}_f0.out | cut -c1-330; }
yard() { out=$1; shift; F=""; for t in "$@"; do [ -f $D/oid_${t%%:*}_f0.npz ] && F="$F $D/oid_${t%%:*}_f0.npz:${t##*:}"; done; THREADS=4 $PY experiments/diag_1115/chan_value_cond3.py $D/oid_t25nbm1L2Lt4_f0.npz:m1L2L $F > $out 2>&1; grep -v Warning $out | cut -c1-400; }
date; echo "waiting for the m2B training (pid $PB)"; while kill -0 $PB 2>/dev/null; do sleep 60; done
date; grep "epoch 40/40\|done" runs/midnet2_m2B_f0.out | cut -c1-200; [ -f $D/m2B_fold0.pt ] || echo "*** m2B failed ***"
env $M2 $PY experiments/midnet2.py m2E 80 0 > runs/midnet2_m2E_f0.out 2>&1 & pE=$!
if [ -f $D/m2B_fold0.pt ]; then sleep 120; fuse t25nbm1L2Bt4 m1L,m2B 4; fuse t25nbm1L2L2Bt4 m1L,m2L,m2B 4; fi
env MD_INIT=m2L $M2 $PY experiments/midnet2.py m2W 40 0 > runs/midnet2_m2W_f0.out 2>&1 & pW=$!
yard runs/chan_value_cond3_f0_p4a.out t25nbm1L2Lt8:tta8 t25nbm1L2Bt4:m1L2B t25nbm1L2L2Bt4:m1L2L2B
date; echo P4A_EVAL_DONE
wait $pW; date; grep "initialised\|epoch 40/40\|done" runs/midnet2_m2W_f0.out | cut -c1-200
$PY experiments/midnet.py m1E 120 0 > runs/midnet_m1E_f0.out 2>&1 & pM=$!
if [ -f $D/m2W_fold0.pt ]; then sleep 120; fuse t25nbm1L2Wt4 m1L,m2W 4; fuse t25nbm1L2L2Wt4 m1L,m2L,m2W 4; [ -f $D/m2B_fold0.pt ] && fuse t25nbm1L2W2Bt4 m1L,m2W,m2B 4; else echo "*** m2W failed ***"; fi
yard runs/chan_value_cond3_f0_p4w.out t25nbm1L2Wt4:m1L2W t25nbm1L2L2Wt4:m1L2L2W t25nbm1L2W2Bt4:m1L2W2B t25nbm1L2Bt4:m1L2B
date; echo P4W_EVAL_DONE
wait $pE; wait $pM; date; grep "epoch 80/80\|done" runs/midnet2_m2E_f0.out | cut -c1-200; grep "epoch 120/120\|done" runs/midnet_m1E_f0.out | cut -c1-200
[ -f $D/m2E_fold0.pt ] && fuse t25nbm1L2Et4 m1L,m2E 4 || echo "*** m2E failed ***"
[ -f $D/m1E_fold0.pt ] && fuse t25nbm1E2Lt4 m1E,m2L 4 || echo "*** m1E failed ***"
[ -f $D/m2E_fold0.pt ] && [ -f $D/m2B_fold0.pt ] && fuse t25nbm1L2E2Bt4 m1L,m2E,m2B 4
[ -f $D/m2E_fold0.pt ] && [ -f $D/m1E_fold0.pt ] && fuse t25nbm1E2Et4 m1E,m2E 4
yard runs/chan_value_cond3_f0_p4b.out t25nbm1L2Et4:m1L2E t25nbm1E2Lt4:m1E2L t25nbm1L2E2Bt4:m1L2E2B t25nbm1E2Et4:m1E2E t25nbm1L2Wt4:m1L2W
date; echo P4B_EVAL_DONE
