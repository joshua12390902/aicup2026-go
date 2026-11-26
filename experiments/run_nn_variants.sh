#!/bin/bash
# Per-game MLP variants on the C3 pipeline 0 (experiments/nn_stack.py); only the per-game summary lines are kept.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
run() { n=$1; shift; echo "== $n: $*"; $PY -I experiments/nn_stack.py 0 C3 --name $n "$@" 2>&1 | grep -E '^ALL' | cut -c1-330; date; }
run a --d 1024 --layers 3 --drop 0.4
run b --d 512 --layers 2 --drop 0.2
run c --d 512 --layers 4 --drop 0.3
run e --d 512 --layers 3 --drop 0.5
run f --d 512 --layers 3 --drop 0.3 --wd 0.3 --lr 5e-4
echo NN_VARIANTS_DONE
