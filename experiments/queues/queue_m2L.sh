#!/bin/bash
# 2026-11-18 (user approved the remaining four folds): m2L (m2 configuration, 40 epochs) folds 1-4, at most two at a time, each started when >= 21 GB of GPU memory are free
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"
until grep -q "^done" runs/midnet2_m2L_f0.out; do sleep 60; done; date; echo "fold 0 done"
for k in 1 2 3 4; do
  [ -f data_proc/exp/idnet/m2L_fold$k.pt ] && { echo "fold $k exists"; continue; }
  until [ "$(pgrep -fc 'midnet2.py m2L')" -lt 2 ] && [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 25000 ]; do sleep 60; done
  date; echo "starting fold $k"; MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96 nohup $PY experiments/midnet2.py m2L 40 $k > runs/midnet2_m2L_f$k.out 2>&1 &
  sleep 240
done
wait; date; for k in 0 1 2 3 4; do grep "held-out" runs/midnet2_m2L_f$k.out | tail -n 1 | cut -c1-200; done; echo M2L_ALL_DONE
