#!/bin/bash
# Hand-crafted style features (experiments/style_feats.py) added to the C3 pipeline 0 (PLAN 2026-11-07): full stacker + opponent stacker on the
# augmented tables (data_proc/exp/sty/*.pkl, +54 columns t_sty_* / o_sty_*), then the big question-level evaluation, paired with C3.
#   bash experiments/run_style.sh [WAIT_MARKER_FILE WAIT_PATTERN]
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
if [ -n "$1" ]; then until grep -q "$2" "$1" 2>/dev/null; do sleep 120; done; fi; date
TB=""; CN=""; for t in A B_val B_tr C1 C2 C3; do TB="$TB data_proc/exp/sty/kata_games$t.pkl"; CN="$CN data_proc/cnn_logits_v5all_$t.npz"; done
DROP='^(x_|y_|xopen_|xmid_|xend_|yopen_|ymid_|yend_|d_mle$|e_)'; KEEP='^(o_|n_moves$|color$|hd)'; T=S1C3
[ -f runs/cv_AB${T}d0_v5/meta.json ] || nice -n 5 $PY -I src/stack_cv.py --name AB${T}d0_v5 --table $TB --cnn $CN --threads 6 --seed-start 0 --feat-drop "$DROP" 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
[ -f runs/cv_AB${T}o0/meta.json ] || nice -n 5 $PY -I src/stack_cv.py --name AB${T}o0 --table $TB --threads 6 --seed-start 0 --feat-keep "$KEEP" 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
nice -n 5 $PY -I experiments/qset_big.py 0 0 e $T 2>&1 | grep -v "fold [0-9]:" | cut -c1-420
$PY -I experiments/qbig_cmp.py 0 0 e C3 $T 2>&1 | cut -c1-420
$PY -I experiments/qbig_cmp.py 0 0 e C3 D2 $T 2>&1 | cut -c1-420
date; echo STYLE_DONE
