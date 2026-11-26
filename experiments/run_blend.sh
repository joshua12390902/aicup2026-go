#!/bin/bash
# Fixed-symmetry stacker's question models (needed by any test-day path that uses it), then the blend comparison: fixed + extra features, and a seed control for plain variance reduction.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
C="data_proc/cnn_logits_v5_A.npz data_proc/cnn_logits_v5_B_val.npz data_proc/cnn_logits_v5_B_tr.npz"
date; ls runs/cv_ABf_v5/agg_gbm_s4.txt 2>/dev/null || $PY -I src/fit_agg_gbm.py runs/cv_ABf_v5 --table data_proc/kata_gamesF.pkl 2>&1 | tail -n 3 | cut -c1-190
date; [ -f runs/cv_ABfx_v5/meta.json ] || $PY -I src/stack_cv.py --name ABfx_v5 --table data_proc/kata_gamesF.pkl --cnn $C --threads 8 2>&1 | grep -E 'features,|OOF single|saved|Error' | cut -c1-190
date; [ -f runs/cv_ABr1_v5/meta.json ] || $PY -I src/stack_cv.py --name ABr1_v5 --table data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl --cnn $C --threads 8 --seed-start 1 2>&1 | grep -E 'features,|OOF single|saved|Error' | cut -c1-190
for s in 0 1; do date; echo "== question seed $s"; $PY -I experiments/blend_cv.py $s 2>&1 | grep -v -E 'Warning|var = '; done
date; echo BLEND2_DONE
