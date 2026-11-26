#!/bin/bash
# Per-game tables with the 2026-11-03 extra features (stack_features.extra_stats): same games as kata_games{A,B_val,B_tr}.pkl, new names *x.pkl
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
P="15k 8k 6k 4k 3k 2k 1k 1d 3d 5d 7d"
for t in A:kataA B_val:kataB_val B_tr:kataB_tr; do n=${t%%:*}; d=${t##*:}; $PY -I src/stack_features.py --dirs data_proc/$d --profiles $P --profiles2 --out data_proc/kata_games${n}x.pkl 2>&1 | tail -n 1 | cut -c1-140; done
echo TABLES_X_DONE
