#!/bin/bash
# Rebuild after the 11/02 wipe: retrain the best known CNN recipe (b0 baseline + auxiliary policy head = e18_policy1, +0.027 before the wipe)
# on the v1.1 parse (handicap-aware). Shares the GPU with the KataGo round-A extraction.
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True GPU_FRAC=${GPU_FRAC:-0.3}
B="--ch 128 --blocks 10 --epochs 20 --steps 2000 --bags 32 --games-min 1 --games-max 4 --moves 16 --ema 0.9995 --workers 12 --lr 5e-4"
scripts/run_exp.sh e18r_policy1 $B --policy-w 1
