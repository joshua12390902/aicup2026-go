#!/bin/bash
# Learning curve over the number of training PLAYERS (PLAN 2026-11-07): stackers and question models trained on 50% / 25% of the players
# (nested subsets), evaluated on the same 15,648 questions as the full C3 pipeline (experiments/qset_big.py 0 0 e).
#   bash experiments/run_player_curve.sh [WAIT_MARKER_FILE WAIT_PATTERN]
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
if [ -n "$1" ]; then until grep -q "$2" "$1" 2>/dev/null; do sleep 120; done; fi; date
TB="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; CN="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz"
for t in C1 C2 C3; do TB="$TB data_proc/kata_games$t.pkl"; CN="$CN data_proc/cnn_logits_v5all_$t.npz"; done
DROP='^(x_|y_|xopen_|xmid_|xend_|yopen_|ymid_|yend_|d_mle$|e_)'; KEEP='^(o_|n_moves$|color$|hd)'
for pc in 50 25; do fr=0.$pc; T=P${pc}C3
  [ -f runs/cv_AB${T}d0_v5/meta.json ] || nice -n 5 $PY -I src/stack_cv.py --name AB${T}d0_v5 --table $TB --cnn $CN --threads 6 --seed-start 0 --feat-drop "$DROP" --train-frac $fr 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
  [ -f runs/cv_AB${T}o0/meta.json ] || nice -n 5 $PY -I src/stack_cv.py --name AB${T}o0 --table $TB --threads 6 --seed-start 0 --feat-keep "$KEEP" --train-frac $fr 2>&1 | grep -E 'OOF single|Error' | cut -c1-150
  PFRAC=$fr nice -n 5 $PY -I experiments/qset_big.py 0 0 e $T 2>&1 | grep -v "fold [0-9]:" | cut -c1-420
done
$PY -I experiments/qbig_cmp.py 0 0 e C3 P50C3 P25C3 2>&1 | cut -c1-420
date; echo PLAYER_CURVE_DONE
