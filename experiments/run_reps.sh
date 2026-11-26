#!/bin/bash
# Question GBMs trained on 18 (instead of 6) simulated questions per player (QREPS=18, caches r18); set-model caches copied from C3 so the
# comparison isolates the GBM change; compared with the cap-20 caches (run_cap.sh) which differ only in the number of questions.  runs/reps.out
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; date
QLOSS=r18 QREPS=18 nice $PY -I experiments/qset_big.py 0 0 e C3 2>&1 | grep -v Warning | cut -c1-250
until grep -q CAP_DONE runs/cap.out; do sleep 60; done
nice $PY -I experiments/qbig_cmp.py 0 0 e C3 cap r18 2>&1 | grep -v Warning | cut -c1-250; date; echo REPS_DONE
