#!/bin/bash
# After test day: build the human-SL fine-tuning shards (CPU) once the KataGo extraction is over, then, once v6 has finished on the GPU,
# fine-tune the human-SL network (hsl1) and afterwards train v7 = v6 settings + Bradley-Terry strength head.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
until grep -q ALL_TEST_DONE runs/test_day_fixed.out 2>/dev/null; do sleep 60; done; date
[ -f data_proc/hsl/val_0000.npz ] || $PY -I experiments/hsl_build.py --per-rank 4000 --val-per-rank 300 --cap 60 --nproc 10 2>&1 | grep -vE 'Warning|warn' | tee -a runs/hsl_build.out
until grep -q '^done\.' runs/v6_policy/log.txt 2>/dev/null || [ -f runs/v6_policy/final.pt ]; do sleep 120; done; date; echo "v6 finished, GPU free"
[ -f runs/hsl1/final_done ] || { GPU_FRAC=0.9 $PY -I src/hsl_train.py --name hsl1 --epochs 3 --steps 4000 --bags 12 --moves 16 --lr 2e-5 --head-lr 1e-3 2>&1 | grep -vE 'Warning|warn' | tee -a runs/hsl1.out; touch runs/hsl1/final_done; }
date; echo HSL1_DONE
[ -f runs/v7_bt/final.pt ] || GPU_FRAC=0.9 $PY -I src/train.py --name v7_bt --ch 192 --blocks 16 --epochs 30 --steps 2000 --bags 32 --games-min 1 --games-max 4 --moves 12 --use-opp --libs --ema 0.9995 --workers 12 --lr 5e-4 --policy-w 1 --bt-w 1 2>&1 | grep -vE 'Warning|warn' | tee -a runs/v7_bt.out
date; echo V7_DONE
