#!/bin/bash
# E10b/E10c: ablations of the multi-task set model (research/experiment_roadmap.md): no small-loss filter; no filter and no contrastive head.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
QLOSS=mt0 MT_DROP=0 nice -n 5 $PY -I experiments/qset_big.py 0 0 e C3 2>&1 | grep -v 'fold [0-9]:' | cut -c1-420
$PY -I experiments/qbig_cmp.py 0 0 e C3 mt mt0 2>&1 | cut -c1-420
QLOSS=mtb MT_DROP=0 MT_LAM_A=0 nice -n 5 $PY -I experiments/qset_big.py 0 0 e C3 2>&1 | grep -v 'fold [0-9]:' | cut -c1-420
$PY -I experiments/qbig_cmp.py 0 0 e C3 mt mt0 mtb 2>&1 | cut -c1-420
date; echo MT0_DONE
