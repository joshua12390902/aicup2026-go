#!/bin/bash
# set models (experiments/qset.py, default configuration) for the other pipelines of the production blend, one question seed per call;
# then the blend study (experiments/blend4_cv.py).   bash experiments/run_qset_arms.sh SEED
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; s=$1
for arm in new1 c1 fixed; do
  [ -f data_proc/exp/qprob3/qs_${arm}_q$s.npy ] || $PY -I experiments/qset.py $s --arm $arm > runs/qset_arm_${arm}_$s.out 2>&1; echo "== $arm seed $s"; grep -E '^(question GBM |set model|mean of both)' runs/qset_arm_${arm}_$s.out | cut -c1-330
done; echo "==== blend, seed $s"; $PY -I experiments/blend4_cv.py $s 2>&1 | grep -v Warning | cut -c1-330; echo QSET_ARMS_DONE
