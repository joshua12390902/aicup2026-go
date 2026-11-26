#!/bin/bash
# E33 (2026-11-15, review of the d1qz build): the production blend D1:2,C3:1,C1:1,F:1 was chosen without the opponent-identity channel, and the harness measured the
# channel only on D2 / D1. Here every production group (and D2) answers the SAME single-colour questions (the C3 questions of seed SEED, k 0) with and without the
# channel (t2 + rank profiles, XTAG oid2p); C1 / F in OWN mode (question models trained on their own short tables, as in production; channel rows from the C3 channel
# dir - the channel does not depend on the KataGo pipeline). Then experiments/blend_xch_cmp.py compares the blends.   bash experiments/chain_blend_xch.sh [SEED=0]
SEED=${1:-0}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
h() { name=$1; tag=$2; shift 2; env "$@" nice $PY -I experiments/qset_big.py $SEED 0 es $tag C3 > runs/bx_${name}_s$SEED.out 2>&1; echo "$name done $(date +%H:%M): $(grep -c . runs/bx_${name}_s$SEED.out) lines, $(grep -c 'Error\|Traceback' runs/bx_${name}_s$SEED.out) errors"; }
CX="XCH=runs/cv_ABC3oidt2wp0 XTAG=oid2p"
(h d1x D1 XCH=runs/cv_ABD1oidt2wp0 XTAG=oid2p; h d1 D1 BX=1; h d2x D2 XCH=runs/cv_ABD2oidt2wp0 XTAG=oid2p) &
(h c3x C3 $CX; h c1x C1 OWN=1 $CX; h c1 C1 OWN=1; h c3 C3 BX=1) &
(h fx F OWN=1 $CX; h f F OWN=1; h d2 D2 BX=1) &
wait; date; echo BLEND_XCH_RUNS_DONE
[ -f experiments/blend_xch_cmp.py ] && $PY -I experiments/blend_xch_cmp.py $SEED 2>&1 | cut -c1-400
date; echo BLEND_XCH_DONE
