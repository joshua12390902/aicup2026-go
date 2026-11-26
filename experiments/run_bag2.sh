#!/bin/bash
# Five full pipelines per symmetry setting: the clean comparison, then question models for all of them (test day needs one set).
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
for s in 0 1; do date; echo "== question seed $s"; $PY -I experiments/blend_cv.py $s 2>&1 | grep -v -E 'Warning|var = ' | grep -v -E '^(base1|base2l|r[234]|f[1234]|basex|fixedx) '; done; echo COMPARE_DONE
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"
for k in 1 2 3 4; do date; [ -f runs/cv_ABfr${k}_v5/agg_gbm_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_ABfr${k}_v5 --table data_proc/kata_gamesF.pkl --seed $k --no-check 2>&1 | tail -n 1 | cut -c1-150; done
for k in 1 2 3 4; do date; [ -f runs/cv_ABr${k}_v5/agg_gbm_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_ABr${k}_v5 --table $A --seed $k --no-check 2>&1 | tail -n 1 | cut -c1-150; done
date; echo BAG2_DONE
