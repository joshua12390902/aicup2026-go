#!/bin/bash
# Per-side CNN logits (v5) for the analysed games, appended to the symmetric tables; one-side stackers with them; question-level channels.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; date
for t in A B_val B_tr; do [ -f data_proc/cnn_side_v5_$t.npz ] || GPU_FRAC=0.25 $PY -I src/cnn_game_logits.py --ckpt runs/v5_policy/best.pt --games data_proc/kata_games$t.pkl --out data_proc/cnn_side_v5_$t.npz --cap 0 --by-side --nproc 5 2>&1 | tail -n 1; done; date
$PY -I experiments/add_cnn_side.py data_proc/cnn_side_v5_A.npz data_proc/cnn_side_v5_B_val.npz data_proc/cnn_side_v5_B_tr.npz -- data_proc/kata_gamesA_sym.pkl data_proc/kata_gamesA_symc.pkl data_proc/kata_gamesB_val_sym.pkl data_proc/kata_gamesB_val_symc.pkl data_proc/kata_gamesB_tr_sym.pkl data_proc/kata_gamesB_tr_symc.pkl
S="data_proc/kata_gamesA_symc.pkl data_proc/kata_gamesB_val_symc.pkl data_proc/kata_gamesB_tr_symc.pkl"
[ -f runs/cv_ABoc/meta.json ] || $PY -I src/stack_cv.py --name ABoc --table $S --threads 6 --seed-start 0 --feat-keep '^(o_|oopen_|omid_|oend_|y_|yopen_|ymid_|yend_|cnno_|n_moves$|color$|hd)' 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
[ -f runs/cv_ABco/meta.json ] || $PY -I src/stack_cv.py --name ABco --table $S --threads 6 --seed-start 0 --feat-keep '^(cnno_|n_moves$|color$|hd)' 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
[ -f runs/cv_ABct/meta.json ] || $PY -I src/stack_cv.py --name ABct --table $S --threads 6 --seed-start 0 --feat-keep '^(cnnt_|n_moves$|color$|hd)' 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
date; for s in 0 1; do echo "== seed $s"; $PY -I experiments/twochan2.py $s runs/cv_ABo runs/cv_ABoc runs/cv_ABco runs/cv_ABct 2>&1 | grep --line-buffered -v Warning; done; date; echo CNNSIDE_DONE
