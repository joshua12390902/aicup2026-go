#!/bin/bash
# 2026-11-18 v2 of runs/queue_m2L.sh (fold 1 was started by v1 at 17:21): folds 2-4, at most two at a time, each started when >= 21 GB of GPU memory are free,
# no fusion is running and runs/queue_m2L.hold is absent (fold-0 fusions of the pilots need about 13 GB next to one training)
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"
for k in 2 3 4; do
  [ -f data_proc/exp/idnet/m2L_fold$k.pt ] && { echo "fold $k exists"; continue; }
  until [ ! -e runs/queue_m2L.hold ] && ! pgrep -f idnet_nbfuse.py > /dev/null && [ "$(pgrep -fc 'midnet2.py m2L')" -lt 2 ] && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 25000 ]; do sleep 60; done
  date; echo "starting fold $k"; MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96 nohup $PY experiments/midnet2.py m2L 40 $k > runs/midnet2_m2L_f$k.out 2>&1 &
  sleep 240
done
until [ "$(cat runs/midnet2_m2L_f[1-4].out | grep -c '^done')" = 4 ]; do sleep 120; pgrep -f 'midnet2.py m2L' > /dev/null || break; done
date; for k in 0 1 2 3 4; do grep "held-out" runs/midnet2_m2L_f$k.out | tail -n 1 | cut -c1-200; done; [ "$(cat runs/midnet2_m2L_f[1-4].out | grep -c '^done')" = 4 ] && echo M2L_ALL_DONE || echo "*** a fold did not finish ***"
