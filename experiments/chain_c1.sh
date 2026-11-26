#!/bin/bash
# Round C stage TAG (C1: every player >= 10 analysed games) in the opponent-channel pipeline: one full stacker and one opponent stacker on
# A+B+C*, paired comparison with the current pipeline (experiments/c1_cv.py).   bash experiments/chain_c1.sh [C1|C2|C3]
TAG=${1:-C1}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; date
case $TAG in C1) X="C1";; C2) X="C1 C2";; C3) X="C1 C2 C3";; esac
T="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; C="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz"
for t in $X; do T="$T data_proc/kata_games$t.pkl"; C="$C data_proc/cnn_logits_v5all_$t.npz"; done
[ -f runs/cv_AB${TAG}a0_v5/meta.json ] || $PY -I src/stack_cv.py --name AB${TAG}a0_v5 --table $T --cnn $C --threads 6 --seed-start 0 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
[ -f runs/cv_AB${TAG}o0/meta.json ] || $PY -I src/stack_cv.py --name AB${TAG}o0 --table $T --threads 6 --seed-start 0 --feat-keep '^(o_|n_moves$|color$|hd)' 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
date; for s in 0 1; do echo "== seed $s"; $PY -I experiments/c1_cv.py $s $TAG 2>&1 | grep --line-buffered -v Warning; done; date; echo ${TAG}CV_DONE
