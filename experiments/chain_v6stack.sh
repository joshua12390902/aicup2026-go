#!/bin/bash
# Does v6 beat v5 inside the final pipeline? v6 logits from every move, 5 random-symmetry stackers on them, question models, paired comparison
# against the v5 all-moves stackers (experiments/run_allmoves.sh must have produced runs/cv_ABa{0..4}_v5).
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
until grep -q '^done\.' runs/v6_policy/log.txt 2>/dev/null || [ -f runs/v6_policy/final.pt ]; do sleep 60; done; date
for t in A B_val B_tr; do [ -f data_proc/cnn_logits_v6all_$t.npz ] || GPU_FRAC=0.3 $PY -I src/cnn_game_logits.py --ckpt runs/v6_policy/best.pt --games data_proc/kata_games$t.pkl --out data_proc/cnn_logits_v6all_$t.npz --cap 0 --nproc 6 2>&1 | tail -n 1; done; date
until [ -f runs/cv_ABa4_v5/meta.json ]; do sleep 120; done  # the v5 all-moves stackers come first (same CPU)
C="data_proc/cnn_logits_v6all_A.npz data_proc/cnn_logits_v6all_B_val.npz data_proc/cnn_logits_v6all_B_tr.npz"; A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"
for k in 0 1 2 3 4; do [ -f runs/cv_ABa${k}_v6/meta.json ] || $PY -I src/stack_cv.py --name ABa${k}_v6 --table $A --cnn $C --threads 6 --seed-start $k 2>&1 | grep -E 'OOF single|Error' | cut -c1-150; done; date
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/blend_cv.py $s --arms v6 2>&1 | grep -v -E 'Warning|var = '; done
date; echo V6STACK_DONE
