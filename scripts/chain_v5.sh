#!/bin/bash
# After the rebuilt e18r_policy1 finishes: train the pre-wipe "official candidate" v5_policy
# (v4 recipe 160x12 + opponent moves + liberty planes + EMA, plus the auxiliary policy head that gave +0.027 on the 128x10 baseline), v1.1 parse.
cd "$(dirname "$0")/.."
until grep -q '^DONE e18r_policy1' runs/e18r_policy1.out; do sleep 120; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GPU_FRAC=0.45 AICUP_PROC=$PWD/data_proc/v11
date
scripts/run_exp.sh v5_policy --ch 160 --blocks 12 --epochs 30 --steps 2000 --bags 32 --games-min 1 --games-max 4 --moves 12 --use-opp --libs --ema 0.9995 --workers 12 --lr 5e-4 --policy-w 1 > runs/v5_policy.out 2>&1
date; echo CHAIN_V5_DONE
