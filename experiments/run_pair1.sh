#!/bin/bash
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/pair_cv.py $s base=runs/cv_AB_v5 x=runs/cv_ABx_v5 x_qx=runs/cv_ABx_v5+qx 2>&1 | grep -v Warning; done; echo PAIR1_DONE
