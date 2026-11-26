#!/bin/bash
# 2026-11-18: P3 (m1L = m1 with 60 epochs), fold 0: fusion with m2L and the yardstick against m1 + m2L; releases the hold of the m2L queue at the end
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"; D=data_proc/exp/idnet
until grep -q "FUSE_P2_DONE\|attempt 3 failed" runs/fuse_p2_f0.out; do sleep 20; done; date
tag=t25nbm1L2Lt4; for try in 1 2 3; do MID=m1L,m2L MID_TTA=4 $PY experiments/idnet_nbfuse.py $tag t2:384:6,t5 1.25 0 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_${tag}_f0.out; [ -f $D/oid_${tag}_f0.npz ] && break; echo "fusion $tag: attempt $try failed"; sleep 120; done
grep "fusion\|unseen\|largest" runs/idnet_nbfuse_${tag}_f0.out | cut -c1-700; rm -f runs/queue_m2L.hold; date; echo FUSE_P3_DONE
until grep -q "P2_EVAL_DONE" runs/fuse_p2_f0.out; do sleep 20; done
THREADS=4 $PY experiments/diag_1115/chan_value_cond3.py $D/oid_t25nbm12Lt4_f0.npz:m12L $D/oid_t25nbm1L2Lt4_f0.npz:m1L2L $D/oid_t25nbm122Lt4_f0.npz:m122L $D/oid_t25nbm12t4_f0.npz:m12 > runs/chan_value_cond3_f0_m1L2L.out 2>&1; grep -v Warning runs/chan_value_cond3_f0_m1L2L.out | cut -c1-400
date; echo P3_EVAL_DONE
