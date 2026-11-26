#!/bin/bash
# E15 (review 2026-11-08, models #3): the C1 and F pipelines (<= 16 games per player in their tables) were never validated on 15/20-game
# questions; their GBM family was checked by the reviewer (neutral), the set / MT families were not. OWN=1 harness (experiments/qset_big.py):
# C3 questions, TAG evidence from own-fold first-level models for the games missing from the TAG's tables, question models trained on the
# TAG's own games. Base and mt0 set families for C1 and F, then paired comparisons.   bash experiments/run_own.sh > runs/own.out 2>&1
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
until grep -q NOBEST_DONE runs/nobest.out 2>/dev/null; do sleep 60; done; date
for T in C1 F; do
  OWN=1 nice -n 5 $PY -I experiments/qset_big.py 0 0 e $T 2>&1 | grep -v "fold [0-9]:" | cut -c1-420; date; echo ${T}_OWN_DONE
  OWN=1 QLOSS=mt0 MT_DROP=0 nice -n 5 $PY -I experiments/qset_big.py 0 0 e $T 2>&1 | grep -v "fold [0-9]:" | cut -c1-420; date; echo ${T}_OWNMT0_DONE
done
$PY -I experiments/qbig_cmp.py 0 0 e C3 C1own Fown 2>&1 | cut -c1-420
[ -f experiments/own_cmp.py ] && $PY -I experiments/own_cmp.py 2>&1 | cut -c1-420
date; echo OWN_DONE
