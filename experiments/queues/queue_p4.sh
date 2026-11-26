#!/bin/bash
# 2026-11-19 P4 pilots, fold 0 (PLAN 16:43): capacity (m2B = 512 x 8, 40 epochs), longer training (m2E = m2 at 80 epochs, m1E = m1 at 120 epochs), 8 symmetries at inference.
# Run as: nohup bash runs/queue_p4.sh > runs/queue_p4.out 2>&1 &     (do not edit while it runs)
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"; D=data_proc/exp/idnet
fuse() { tag=$1; for try in 1 2 3; do MID=$2 MID_TTA=$3 $PY experiments/idnet_nbfuse.py $tag t2:384:6,t5 1.25 0 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_${tag}_f0.out; [ -f $D/oid_${tag}_f0.npz ] && break; echo "fusion $tag: attempt $try failed"; sleep 120; done; grep "fusion (half\|unseen target" runs/idnet_nbfuse_${tag}_f0.out | cut -c1-330; }
date; MD_D=512 MD_LAYERS=8 MD_HID=1408 MD_K=96 $PY experiments/midnet2.py m2B 40 0 > runs/midnet2_m2B_f0.out 2>&1 & pB=$!
sleep 240; fuse t25nbm1L2Lt8 m1L,m2L 8
wait $pB; date; grep "epoch 40/40\|done" runs/midnet2_m2B_f0.out | cut -c1-200; [ -f $D/m2B_fold0.pt ] || echo "*** m2B failed ***"
MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96 $PY experiments/midnet2.py m2E 80 0 > runs/midnet2_m2E_f0.out 2>&1 & pE=$!
sleep 120; $PY experiments/midnet.py m1E 120 0 > runs/midnet_m1E_f0.out 2>&1 & pM=$!
if [ -f $D/m2B_fold0.pt ]; then sleep 120; fuse t25nbm1L2Bt4 m1L,m2B 4; fuse t25nbm1L2L2Bt4 m1L,m2L,m2B 4; fi
F=""; for t in t25nbm1L2Lt8:tta8 t25nbm1L2Bt4:m1L2B t25nbm1L2L2Bt4:m1L2L2B; do [ -f $D/oid_${t%%:*}_f0.npz ] && F="$F $D/oid_${t%%:*}_f0.npz:${t##*:}"; done
THREADS=4 $PY experiments/diag_1115/chan_value_cond3.py $D/oid_t25nbm1L2Lt4_f0.npz:m1L2L $F > runs/chan_value_cond3_f0_p4a.out 2>&1; grep -v Warning runs/chan_value_cond3_f0_p4a.out | cut -c1-400
date; echo P4A_EVAL_DONE
wait $pE; wait $pM; date; grep "epoch 80/80\|done" runs/midnet2_m2E_f0.out | cut -c1-200; grep "epoch 120/120\|done" runs/midnet_m1E_f0.out | cut -c1-200
F=""
[ -f $D/m2E_fold0.pt ] && { fuse t25nbm1L2Et4 m1L,m2E 4; F="$F $D/oid_t25nbm1L2Et4_f0.npz:m1L2E"; } || echo "*** m2E failed ***"
[ -f $D/m1E_fold0.pt ] && { fuse t25nbm1E2Lt4 m1E,m2L 4; F="$F $D/oid_t25nbm1E2Lt4_f0.npz:m1E2L"; } || echo "*** m1E failed ***"
[ -f $D/m2E_fold0.pt ] && [ -f $D/m2B_fold0.pt ] && { fuse t25nbm1L2E2Bt4 m1L,m2E,m2B 4; F="$F $D/oid_t25nbm1L2E2Bt4_f0.npz:m1L2E2B"; }
[ -f $D/m2E_fold0.pt ] && [ -f $D/m1E_fold0.pt ] && { fuse t25nbm1E2Et4 m1E,m2E 4; F="$F $D/oid_t25nbm1E2Et4_f0.npz:m1E2E"; }
THREADS=4 $PY experiments/diag_1115/chan_value_cond3.py $D/oid_t25nbm1L2Lt4_f0.npz:m1L2L $F > runs/chan_value_cond3_f0_p4b.out 2>&1; grep -v Warning runs/chan_value_cond3_f0_p4b.out | cut -c1-400
date; echo P4B_EVAL_DONE
