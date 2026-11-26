#!/bin/bash
# Helper for experiments/chain_dx_sub.sh <TAG>: builds the stackers of the LAST pipelines (default k = 4, then 3) with exactly the chain's
# commands while the chain works through k = 0, 1, 2; the chain skips a pipeline whose meta.json exists. Then the question GBMs of the same
# pipelines once the chain has passed its paired comparison.     bash experiments/help_dx_stack.sh D1|D2 ["4 3"]
TAG=${1:-D1}; KS=${2:-"4 3"}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
until grep -q "ROUND_${TAG}_DONE" runs/chain_round_d.out 2>/dev/null; do sleep 60; done; date
case $TAG in D1) X="C1 C2 C3 D1";; D2) X="C1 C2 C3 D1 D2";; esac
TB="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; CN="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz"
for t in $X; do TB="$TB data_proc/kata_games$t.pkl"; CN="$CN data_proc/cnn_logits_v5all_$t.npz"; done
DROP='^(x_|y_|xopen_|xmid_|xend_|yopen_|ymid_|yend_|d_mle$|e_)'; KEEP='^(o_|n_moves$|color$|hd)'
for k in $KS; do
  [ -d runs/cv_AB${TAG}d${k}_v5 ] || $PY -I src/stack_cv.py --name AB${TAG}d${k}_v5 --table $TB --cnn $CN --threads 6 --seed-start $k --feat-drop "$DROP" 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
  [ -d runs/cv_AB${TAG}o${k} ] || $PY -I src/stack_cv.py --name AB${TAG}o${k} --table $TB --threads 6 --seed-start $k --feat-keep "$KEEP" 2>&1 | grep -E 'OOF single|Error' | cut -c1-150
  date
done; echo HELP_STACKERS_DONE
until grep -q CV_DONE runs/chain_dx_${TAG}.out 2>/dev/null; do sleep 30; done
for k in $KS; do
  [ -f runs/cv_AB${TAG}d${k}_v5/agg_gbmO_s0.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_AB${TAG}d${k}_v5 --table $TB --seed $k --no-check --chan runs/cv_AB${TAG}o${k} --extras --out-prefix agg_gbmO 2>&1 | tail -n 1 | cut -c1-100
  [ -f runs/cv_AB${TAG}d${k}_v5/agg_gbmON_s0.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_AB${TAG}d${k}_v5 --table $TB --seed $k --no-check --chan runs/cv_AB${TAG}o${k} --extras --nset 5,10,15,20 --out-prefix agg_gbmON 2>&1 | tail -n 1 | cut -c1-100
done; date; echo HELP_QMODELS_DONE
