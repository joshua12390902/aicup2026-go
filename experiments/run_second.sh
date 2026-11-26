#!/bin/bash
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/second_level.py $s 2>&1 | grep -v Warning; done; echo SECOND_DONE
