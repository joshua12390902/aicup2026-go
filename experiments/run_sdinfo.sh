#!/bin/bash
# 2026-11-11 (relaxed adoption rule): does self-distillation of the set family (E16) still help with the info features on single-colour questions?
# QLOSS=sd students (alpha 0.5) with PAR=1 H1S=1 (tag pq); caches set*_<G>xpqsd50*. Usage: run_sdinfo.sh GROUP REF SEED K
cd "$(dirname "$0")/.."; G=$1; REF=$2; SEED=${3:-0}; K=${4:-0}
(date; PAR=1 H1S=1 XTAG=pq QLOSS=sd SD_ALPHA=0.5 nice ${PYTHON:-python} -I experiments/qset_big.py $SEED $K es $G $REF; echo SDINFO_DONE; date) > runs/sdinfo_${G}_es_s${SEED}k$K.out 2>&1
