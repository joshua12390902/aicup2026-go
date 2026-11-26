#!/bin/bash
# Second batch of per-game MLP variants on the C3 pipeline 0 (experiments/nn_stack.py): more seeds, wider + deeper with more dropout, label smoothing.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
run() { n=$1; shift; echo "== $n: $*"; $PY -I experiments/nn_stack.py 0 C3 --name $n "$@" 2>&1 | grep -E '^ALL' | cut -c1-330; date; }
run g --drop 0.5 --seeds 6
run h --d 1024 --layers 4 --drop 0.5
run i --drop 0.5 --smooth 0.05
run j --drop 0.6 --d 768
echo NN_VARIANTS2_DONE
