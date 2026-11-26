#!/bin/bash
# second_nset.py with the both arm (uniform + test-like question models averaged), two question seeds.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
for s in 0 1; do date; echo "== question seed $s"; $PY -I experiments/second_nset.py $s 2>&1 | grep -v -E 'Warning|arm [0-9]'; done; date; echo NSET2_DONE
