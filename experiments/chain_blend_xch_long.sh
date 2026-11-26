#!/bin/bash
# E33, long questions (2026-11-15): the C3 questions of chain_blend_xch.sh are short in single-colour mode (mean 8.3 games, 3% with 15 or 20), but half of the
# test questions have 15 or 20 games and the C1 / F question models only ever train on short questions. Here the production groups D1, C3 and C1 answer the
# D2 questions (single colour, sizes 5 / 10 / 15 / 20 from 40 games per player) in OWN mode: evidence of the games outside the group's tables from the group's
# own-fold first-level models (as on test day), question models trained on the group's own games (as in production). With and without the channel (t2 + rank
# profiles; channel rows of runs/cv_ABD2oidt2wp0). F cannot take part (no fixed-symmetry features for the D1 / D2 games). D2 itself is cached (XTAG oid2p).
#   bash experiments/chain_blend_xch_long.sh [SEED=0] [REF=D2]
SEED=${1:-0}; REF=${2:-D2}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
h() { name=$1; tag=$2; shift 2; env OWN=1 "$@" nice $PY -I experiments/qset_big.py $SEED 0 es $tag $REF > runs/bxl_${name}_s$SEED$REF.out 2>&1; echo "$name done $(date +%H:%M): $(grep -c 'Error\|Traceback' runs/bxl_${name}_s$SEED$REF.out) errors"; }
CX="XCH=runs/cv_AB${REF}oidt2wp0 XTAG=oid2p"
(h c1x C1 $CX; h c3x C3 $CX; h d1x D1 $CX) &
(h c1 C1 BX=1; h c3 C3 BX=1; h d1 D1 BX=1) &
wait; date; echo BLEND_XCH_LONG_RUNS_DONE
