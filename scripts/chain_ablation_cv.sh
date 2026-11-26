#!/bin/bash
# Report ablations of the per-game stacker (CPU only). Waits for the agg_q2 run to finish first.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
while kill -0 342867 2>/dev/null; do sleep 20; done
T="--table data_proc/kata_games8p.pkl data_proc/kata_games3p.pkl data_proc/kata_val8pf.pkl --cnn data_proc/cnn_logits_v4_v11.npz data_proc/cnn_logits_v4_r3_v11.npz data_proc/cnn_logits_v4_val8_v11.npz --threads 4"
$PY -I src/stack_cv.py --name abl_nocnn    $T --feat-drop '^cnn_'                      > runs/cv_abl_nocnn.out 2>&1
$PY -I src/stack_cv.py --name abl_cnnonly  $T --feat-keep '^(cnn_|hd|n_moves|color)'   > runs/cv_abl_cnnonly.out 2>&1
$PY -I src/stack_cv.py --name abl_nohuman  $T --feat-drop '_lh|_best|_post'            > runs/cv_abl_nohuman.out 2>&1
$PY -I src/stack_cv.py --name abl_pw05     $T --player-weight 0.5                      > runs/cv_abl_pw05.out 2>&1
for n in abl_nocnn abl_cnnonly abl_nohuman abl_pw05; do $PY -I src/agg_compare.py runs/cv_$n > runs/agg/cmp_$n.out 2>&1; done
echo CHAIN_DONE
