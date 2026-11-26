#!/bin/bash
# Learning curve of the first-level stacker (experiments/learning_curve.py): subsample tables, two stackers, comparison.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
C="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz"
date; $PY -I experiments/learning_curve.py --make
for f in 50 75; do [ -f runs/cv_LC$f/meta.json ] || $PY -I src/stack_cv.py --name LC$f --table data_proc/exp/lc_$f.pkl --cnn $C --threads 8 --seed-start 0 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150; done; date
$PY -I experiments/learning_curve.py 2>&1 | grep -v Warning
date; echo LC_DONE
