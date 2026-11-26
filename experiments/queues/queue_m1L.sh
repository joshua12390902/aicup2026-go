#!/bin/bash
# 2026-11-18: m1L (m1 configuration, 60 epochs) folds 1-4 after the m2L folds (P3 passed: +0.0083 nats on top of m2L); four at a time (about 8.5 GB each)
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"
until grep -q "M2L_ALL_DONE\|did not finish" runs/queue_m2L_v2.out; do sleep 120; done; grep -q M2L_ALL_DONE runs/queue_m2L_v2.out || { echo "*** the m2L queue failed ***"; exit 1; }; date
for k in 1 2 3 4; do [ -f data_proc/exp/idnet/m1L_fold$k.pt ] || { nohup $PY experiments/midnet.py m1L 60 $k > runs/midnet_m1L_f$k.out 2>&1 & sleep 90; }; done
wait; date; for k in 0 1 2 3 4; do grep "held-out" runs/midnet_m1L_f$k.out | tail -n 1 | cut -c1-200; done; [ "$(cat runs/midnet_m1L_f[1-4].out | grep -c '^done')" = 4 ] && echo M1L_ALL_DONE || echo "*** a fold did not finish ***"
