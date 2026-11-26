#!/bin/bash
# What is one in-between humanSL profile worth now? (PLAN 2026-11-07) Decides whether a further human-only KataGo pass (rank_5k / 7k / 2d)
# is worth the GPU hours. Three pipelines on the C3 tables, pipeline 0, all without the posterior features (they mix all 11 profiles):
#   X0C3: 11 profiles;  X3C3: without rank_3k (between 4k and 2k);  X1C3: without rank_1k (between 2k and 1d).
# Same 15,648 evaluation questions as the full pipeline (qset_big.py 0 0 e), paired with qbig_cmp.py.
#   bash experiments/run_profile_ablation.sh [WAIT_MARKER_FILE WAIT_PATTERN]
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
if [ -n "$1" ]; then until grep -q "$2" "$1" 2>/dev/null; do sleep 120; done; fi; date
TB="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; CN="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz"
for t in C1 C2 C3; do TB="$TB data_proc/kata_games$t.pkl"; CN="$CN data_proc/cnn_logits_v5all_$t.npz"; done
DROP='^(x_|y_|xopen_|xmid_|xend_|yopen_|ymid_|yend_|d_mle$|e_)'; KEEP='^(o_|n_moves$|color$|hd)'
for arm in "X0C3:post" "X3C3:post|3k" "X1C3:post|1k"; do T=${arm%%:*}; EX=${arm#*:}
  [ -f runs/cv_AB${T}d0_v5/meta.json ] || nice -n 5 $PY -I src/stack_cv.py --name AB${T}d0_v5 --table $TB --cnn $CN --threads 6 --seed-start 0 --feat-drop "$DROP|$EX" 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
  [ -f runs/cv_AB${T}o0/meta.json ] || nice -n 5 $PY -I src/stack_cv.py --name AB${T}o0 --table $TB --threads 6 --seed-start 0 --feat-keep "$KEEP" --feat-drop "$EX" 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
  nice -n 5 $PY -I experiments/qset_big.py 0 0 e $T 2>&1 | grep -v "fold [0-9]:" | cut -c1-420
done
$PY -I experiments/qbig_cmp.py 0 0 e X0C3 X3C3 X1C3 2>&1 | cut -c1-420
$PY -I experiments/qbig_cmp.py 0 0 e C3 X0C3 2>&1 | cut -c1-420
date; echo PROFILE_ABLATION_DONE
