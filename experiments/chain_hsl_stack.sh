#!/bin/bash
# After the human-SL fine-tune: its per-game outputs for the stacker games (GPU inference next to v7), tables with hsl_* columns,
# 5 stackers (v5 all-move logits + hsl features), paired comparison against the v5 all-moves stackers.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
until grep -q HSL1_DONE runs/hsl1.out 2>/dev/null; do sleep 60; done; date
for t in A B_val B_tr; do [ -f data_proc/hsl_logits_hsl1_$t.npz ] && grep -q "wrote" runs/hsl_logits_$t.out 2>/dev/null || GPU_FRAC=0.08 $PY -I src/hsl_game_logits.py --ckpt runs/hsl1/best.pt --games data_proc/kata_games$t.pkl --out data_proc/hsl_logits_hsl1_$t.npz --nproc 8 2>&1 | grep --line-buffered -vE 'Warning|warn' | tee -a runs/hsl_logits_$t.out | tail -n 1; done; date
for t in A B_val B_tr; do [ -f data_proc/kata_games${t}_h1.pkl ] || $PY -I experiments/add_hsl_table.py data_proc/kata_games$t.pkl data_proc/hsl_logits_hsl1_$t.npz data_proc/kata_games${t}_h1.pkl; done
C="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz"; H="data_proc/kata_gamesA_h1.pkl data_proc/kata_gamesB_val_h1.pkl data_proc/kata_gamesB_tr_h1.pkl"
for k in 0 1 2 3 4; do [ -f runs/cv_ABh${k}_v5/meta.json ] || $PY -I src/stack_cv.py --name ABh${k}_v5 --table $H --cnn $C --threads 6 --seed-start $k 2>&1 | grep -E 'features,|OOF single|Error' | cut -c1-150; done; date
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/blend_cv.py $s --arms hsl 2>&1 | grep -v -E 'Warning|var = ' | grep -vE '^(a[1-4]|h[1-4]) '; done
date; echo HSLSTACK_DONE
