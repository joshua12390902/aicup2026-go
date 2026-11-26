#!/bin/bash
# Question-level effect of the per-game MLP (experiments/nn_stack.py): the large test-like evaluation with the first-level evidence replaced by
# the mean of stacker and MLP (MC3) and by the MLP alone (NC3), paired with the C3 pipeline.   bash experiments/run_qbig_nn.sh [k=0] [tags="MC3 NC3"]
K=${1:-0}; TAGS=${2:-"MC3 NC3"}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
for t in $TAGS; do $PY -I experiments/qset_big.py 0 $K e $t 2>&1 | grep -v Warning | grep -E 'games,|^GBM both|^set both' | cut -c1-330; date; done
$PY -I experiments/qbig_cmp.py 0 $K e C3 $TAGS | cut -c1-260; echo QBIG_NN_DONE
