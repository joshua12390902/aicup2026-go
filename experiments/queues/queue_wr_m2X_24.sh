#!/bin/bash
# 2026-11-20: third-cycle folds 2 and 4 of m2X, started only after the R7 chain's fusion (which has no retry) has finished, so that at most two trainings share the GPU with it. Do not edit while it runs.
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; until grep -q "FUSION_DONE\|\*\*\*" runs/chain_r7.out 2>/dev/null; do sleep 60; done; date; bash runs/queue_wr.sh m2X m2W "2 4"
