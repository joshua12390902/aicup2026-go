#!/bin/bash
# 2026-11-20: warm-restart trainings of the m2-sized identity network, one fold after another (fast training step). Do not edit while it runs.
#   bash runs/queue_wr.sh TAG INIT_TAG "FOLDS" [EPOCHS=40]      e.g.  m2W m2L "1 2"
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"; D=data_proc/exp/idnet; TAG=$1; INIT=$2; EP=${4:-40}
for k in $3; do date; [ -f $D/${INIT}_fold$k.pt ] || { echo "*** ${INIT}_fold$k.pt missing ***"; exit 1; }
  MD_FAST=1 MD_INIT=$INIT MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96 $PY experiments/midnet2.py $TAG $EP $k > runs/midnet2_${TAG}_f$k.out 2>&1
  grep "initialised\|epoch $EP/$EP\|done" runs/midnet2_${TAG}_f$k.out | cut -c1-200; [ -f $D/${TAG}_fold$k.pt ] && grep -q "^done" runs/midnet2_${TAG}_f$k.out || { echo "*** $TAG fold $k failed ***"; exit 1; }
done; date; echo "WR_DONE $TAG $3"
