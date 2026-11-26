#!/bin/bash
# Once v6 is done: human-SL fine-tune (hsl1) and v7 (= v6 settings + Bradley-Terry head, 30 epochs) share the GPU at the same time.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
until grep -q '^done\.' runs/v6_policy/log.txt 2>/dev/null || [ -f runs/v6_policy/final.pt ]; do sleep 60; done; date; echo "v6 finished"
tmux new-window -d -t aicup -n hsl1 -c "$PWD" "GPU_FRAC=0.4 $PY -I src/hsl_train.py --name hsl1 --epochs 3 --steps 4000 --bags 12 --moves 16 --lr 2e-5 --head-lr 1e-3 2>&1 | grep -vE 'Warning|warn' | tee -a runs/hsl1.out; echo HSL1_DONE | tee -a runs/hsl1.out; exec bash"
tmux new-window -d -t aicup -n v7 -c "$PWD" "GPU_FRAC=0.55 $PY -I src/train.py --name v7_bt --ch 192 --blocks 16 --epochs 30 --steps 2000 --bags 32 --games-min 1 --games-max 4 --moves 12 --use-opp --libs --ema 0.9995 --workers 10 --lr 5e-4 --policy-w 1 --bt-w 1 2>&1 | grep -vE 'Warning|warn' | tee -a runs/v7_bt.out; echo V7_DONE | tee -a runs/v7_bt.out; exec bash"
echo "launched hsl1 (GPU_FRAC 0.4) and v7_bt (GPU_FRAC 0.55)"
