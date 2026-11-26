#!/bin/bash
# Two evidence channels: per-game stackers on target-side features only and on opponent-side features only (plus handicap, colour, length),
# so the question level can weight them by the number of games (the opponent channel has half the persistent player offset).
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; date
[ -f runs/cv_ABt/meta.json ] || $PY -I src/stack_cv.py --name ABt --table $A --threads 6 --seed-start 0 --feat-keep '^(t_|topen_|tmid_|tend_|n_moves$|color$|hd)' 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
[ -f runs/cv_ABo/meta.json ] || $PY -I src/stack_cv.py --name ABo --table $A --threads 6 --seed-start 0 --feat-keep '^(o_|n_moves$|color$|hd)' 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
date; for s in 0 1; do echo "== seed $s"; $PY -I experiments/twochan.py $s 2>&1 | grep --line-buffered -v Warning; done; date; echo TWOCHAN_DONE
