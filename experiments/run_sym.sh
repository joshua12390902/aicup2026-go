#!/bin/bash
# Rich one-side stackers on the symmetric tables (experiments/build_sym.sh), then their value as question-level channels.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
until grep -q SYM_DONE runs/build_sym.out 2>/dev/null && grep -q TWOCHAN_DONE runs/twochan.out 2>/dev/null; do sleep 30; done; date
S="data_proc/kata_gamesA_sym.pkl data_proc/kata_gamesB_val_sym.pkl data_proc/kata_gamesB_tr_sym.pkl"
[ -f runs/cv_ABos/meta.json ] || $PY -I src/stack_cv.py --name ABos --table $S --threads 6 --seed-start 0 --feat-keep '^(o_|oopen_|omid_|oend_|y_|yopen_|ymid_|yend_|n_moves$|color$|hd)' 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
[ -f runs/cv_ABts/meta.json ] || $PY -I src/stack_cv.py --name ABts --table $S --threads 6 --seed-start 0 --feat-keep '^(t_|topen_|tmid_|tend_|x_|xopen_|xmid_|xend_|n_moves$|color$|hd)' 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
date; for s in 0 1; do echo "== seed $s"; $PY -I experiments/twochan2.py $s runs/cv_ABo runs/cv_ABos runs/cv_ABts 2>&1 | grep --line-buffered -v Warning; done; date; echo SYMCH_DONE
