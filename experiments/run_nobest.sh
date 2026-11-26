#!/bin/bash
# Review follow-up (research/reviews/2026-11-08_data_features.md, finding 2): the 55 `*_best*` features correlate only 0.25-0.32 between the
# two test extractions (random-symmetry noise). Pipeline 0 of C3 rebuilt without them (full stacker + opponent channel, tag NBC3), then the
# 15,648-question harness paired with C3. Stackers on CPU now; the harness part waits for experiments/chain_review_es.sh (GPU) to finish.
#   bash experiments/run_nobest.sh        output runs/nobest.out
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
TB=""; CN=""; for t in A B_val B_tr C1 C2 C3; do TB="$TB data_proc/kata_games$t.pkl"; CN="$CN data_proc/cnn_logits_v5all_$t.npz"; done
DROP='^(x_|y_|xopen_|xmid_|xend_|yopen_|ymid_|yend_|d_mle$|e_)|_best'; KEEP='^(o_|n_moves$|color$|hd)'; T=NBC3   # production DROP (chain_cx_sub.sh) + the best* columns; the first attempt forgot the production part (423 features) and was discarded
[ -f runs/cv_AB${T}d0_v5/meta.json ] || nice -n 10 $PY -I src/stack_cv.py --name AB${T}d0_v5 --table $TB --cnn $CN --threads 8 --seed-start 0 --feat-drop "$DROP" 2>&1 | grep -E 'games,|OOF single|Error|features' | cut -c1-150
[ -f runs/cv_AB${T}o0/meta.json ] || nice -n 10 $PY -I src/stack_cv.py --name AB${T}o0 --table $TB --threads 8 --seed-start 0 --feat-keep "$KEEP" --feat-drop "$DROP" 2>&1 | grep -E 'games,|OOF single|Error|features' | cut -c1-150
date; echo NOBEST_STACKERS_DONE
until grep -q REVIEW_DONE runs/review_es.out 2>/dev/null; do sleep 120; done; date
nice -n 5 $PY -I experiments/qset_big.py 0 0 e $T 2>&1 | grep -v "fold [0-9]:" | cut -c1-420
$PY -I experiments/qbig_cmp.py 0 0 e C3 $T 2>&1 | cut -c1-420
$PY -I experiments/qbig_cmp.py 0 0 e C3 D2 $T 2>&1 | cut -c1-420
date; echo NOBEST_DONE
