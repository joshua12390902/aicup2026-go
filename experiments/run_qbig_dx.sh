#!/bin/bash
# As soon as the first full + opponent stacker of a round-D stage exist: the large test-like evaluation (experiments/qset_big.py, evaluation
# questions from handicap <= 1 games of the C3 game set) for that pipeline, and the paired comparison with C3.   bash experiments/run_qbig_dx.sh D1|D2 [k=0]
TAG=${1:-D1}; K=${2:-0}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
until [ -f runs/cv_AB${TAG}d${K}_v5/meta.json ] && [ -f runs/cv_AB${TAG}o${K}/meta.json ]; do sleep 60; done; sleep 30; date
$PY -I experiments/qset_big.py 0 $K e $TAG 2>&1 | grep -v Warning | cut -c1-330; date
[ -f data_proc/exp/qbig/gbm_k${K}_q0e.npy ] || $PY -I experiments/qset_big.py 0 $K e C3 2>&1 | grep -v Warning | cut -c1-330
T="C3"; for t in D1 D2; do [ -f data_proc/exp/qbig/setN_${t}k${K}_q0e.npy ] && T="$T $t"; done
$PY -I experiments/qbig_cmp.py 0 $K e $T | cut -c1-260; date; echo QBIG_${TAG}_DONE
