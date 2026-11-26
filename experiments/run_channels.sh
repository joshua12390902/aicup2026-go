#!/bin/bash
# E20 (2026-11-11): evidence channels with (possibly) different persistence across a player's games. First-level stackers on subsets of the
# target-side features of the tables of group $1 (C3 | D2), same folds / seed as the production pipeline 0:
#   open / mid / end  = one game phase each (moves 0-59 / 60-159 / 160+);  hsl = human-SL likelihood features of all phases;  main = main-net
#   move-quality features (policy rank / probability, win-rate and score loss) of all phases.
# The harness (experiments/qset_big.py, XCH=...) feeds their out-of-fold evidence to the question models as extra channels.
cd "$(dirname "$0")/.."; P="${PYTHON:-python} -I"; G=${1:-C3}
case $G in C3) T="A B_val B_tr C1 C2 C3";; D2) T="A B_val B_tr C1 C2 C3 D1 D2";; esac
TB=""; for t in $T; do TB="$TB data_proc/kata_games$t.pkl"; done
run() { [ -f runs/cv_AB${G}$1/meta.json ] || nice $P src/stack_cv.py --name AB${G}$1 --table $TB --threads 20 --seed-start 0 --feat-keep "$2" > runs/cv_${G}$1.out 2>&1; grep -E "OOF single" runs/cv_${G}$1.out | sed "s/^/$1: /"; }
run open0 '^(topen_|color$|hd)' &
run mid0 '^(tmid_|color$|hd|n_moves$)' &
run end0 '^(tend_|color$|hd|n_moves$)' &
run hsl0 '^((t|topen|tmid|tend)_(lh|best|post)|color$|hd|n_moves$)' &
run main0 '^((t|topen|tmid|tend)_(lp_|top|lrank|wl_|ll_)|color$|hd|n_moves$)' &
wait; echo CHANNELS_${G}_DONE
