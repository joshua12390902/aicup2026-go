#!/bin/bash
# Seed bagging of the first level, random and fixed symmetry, then the comparison with seed noise averaged out.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
C="data_proc/cnn_logits_v5_A.npz data_proc/cnn_logits_v5_B_val.npz data_proc/cnn_logits_v5_B_tr.npz"; A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"
for k in 2 3 4; do date; [ -f runs/cv_ABr${k}_v5/meta.json ] || $PY -I src/stack_cv.py --name ABr${k}_v5 --table $A --cnn $C --threads 8 --seed-start $k 2>&1 | grep -E 'OOF single|Error' | cut -c1-190; done
for k in 1 2 3 4; do date; [ -f runs/cv_ABfr${k}_v5/meta.json ] || $PY -I src/stack_cv.py --name ABfr${k}_v5 --table data_proc/kata_gamesF.pkl --cnn $C --threads 8 --seed-start $k --feat-drop '^(x_|y_|xopen_|xmid_|xend_|d_mle$|e_)' 2>&1 | grep -E 'OOF single|Error' | cut -c1-190; done
$PY -I experiments/merge_seeds.py runs/cv_ABm5_v5 runs/cv_AB_v5 runs/cv_ABr1_v5 runs/cv_ABr2_v5 runs/cv_ABr3_v5 runs/cv_ABr4_v5
$PY -I experiments/merge_seeds.py runs/cv_ABfm5_v5 runs/cv_ABf_v5 runs/cv_ABfr1_v5 runs/cv_ABfr2_v5 runs/cv_ABfr3_v5 runs/cv_ABfr4_v5
for s in 0 1; do date; echo "== question seed $s"; $PY -I experiments/blend_cv.py $s 2>&1 | grep -v -E 'Warning|var = '; done
date; echo BAG_DONE
