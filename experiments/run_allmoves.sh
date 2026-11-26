#!/bin/bash
# Train/test mismatch found 11/04: the stackers' cnn_ features were computed from 48 target + 48 opponent moves per game (cnn_game_logits.py default --cap 48),
# while predict_stack.py feeds every move of a test game. Recompute the training logits from all moves (--cap 0), retrain the 5+5 stackers on them,
# compare on the simulated questions. Waits for the test-day scripts (GPU), then resumes v6 while LightGBM runs on the CPU.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
until grep -q ALL_TEST_DONE runs/test_day_fixed.out 2>/dev/null; do sleep 60; done; date
for t in A B_val B_tr; do [ -f data_proc/cnn_logits_v5all_$t.npz ] || $PY -I src/cnn_game_logits.py --ckpt runs/v5_policy/best.pt --games data_proc/kata_games$t.pkl --out data_proc/cnn_logits_v5all_$t.npz --cap 0 --nproc 8 2>&1 | tail -n 2; done; date
for p in $(pgrep -f '[t]rain.py --name v6_policy'); do kill -CONT $p; done; echo "v6 resumed"
C="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz"; A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; F=data_proc/kata_gamesF.pkl
for k in 0 1 2 3 4; do
  [ -f runs/cv_ABa${k}_v5/meta.json ] || $PY -I src/stack_cv.py --name ABa${k}_v5 --table $A --cnn $C --threads 8 --seed-start $k 2>&1 | grep -E 'OOF single|Error' | cut -c1-150
  [ -f runs/cv_ABfa${k}_v5/meta.json ] || $PY -I src/stack_cv.py --name ABfa${k}_v5 --table $F --cnn $C --threads 8 --seed-start $k --feat-drop '^(x_|y_|xopen_|xmid_|xend_|d_mle$|e_)' 2>&1 | grep -E 'OOF single|Error' | cut -c1-150
done; date
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/blend_cv.py $s --arms allmoves 2>&1 | grep -v -E 'Warning|var = '; done
date; echo ALLMOVES_DONE
