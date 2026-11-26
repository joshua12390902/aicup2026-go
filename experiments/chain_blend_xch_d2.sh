#!/bin/bash
# E33 validation (2026-11-15): the D2 group itself on the D2 questions of another question seed (K 0), with and without the channel (t2 + rank profiles, XTAG oid2p);
# the other groups come from experiments/chain_blend_xch_long.sh SEED D2.  Then: python experiments/blend_xch_cmp.py SEED D2
#   bash experiments/chain_blend_xch_d2.sh [SEED=1]
SEED=${1:-1}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
(XCH=runs/cv_ABD2oidt2wp0 XTAG=oid2p nice $PY -I experiments/qset_big.py $SEED 0 es D2 D2 > runs/bxl_d2x_s${SEED}D2.out 2>&1; echo "d2x done $(date +%H:%M): $(grep -c 'Error\|Traceback' runs/bxl_d2x_s${SEED}D2.out) errors") &
(nice $PY -I experiments/qset_big.py $SEED 0 es D2 D2 > runs/bxl_d2_s${SEED}D2.out 2>&1; echo "d2 done $(date +%H:%M): $(grep -c 'Error\|Traceback' runs/bxl_d2_s${SEED}D2.out) errors") &
wait; date; echo BLEND_XCH_D2_DONE
