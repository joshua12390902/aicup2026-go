#!/bin/bash
# Per-game tables with a symmetric feature set for the opponent side (AICUP_SYM_OPP=1), from the per-move shards already extracted.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 AICUP_SYM_OPP=1; PY=${PYTHON:-python}; P2="15k 8k 6k 4k 3k 2k 1k 1d 3d 5d 7d"; date
for t in ${@:-A B_val B_tr}; do [ -f data_proc/kata_games${t}_sym.pkl ] || $PY -I src/stack_features.py --dirs data_proc/kata$t --profiles $P2 --profiles2 --out data_proc/kata_games${t}_sym.pkl 2>&1 | grep -E 'games; profiles|Error' | cut -c1-160 & done; wait; date; echo SYM_DONE
