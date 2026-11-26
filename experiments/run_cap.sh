#!/bin/bash
# E09 validation: question GBMs with the training-size cap 20 (qset_big.py since 2026-11-07 12:44; fit_agg_gbm.py likewise) vs the caches
# trained before the cap. The cap only matters for pipelines with > 20 games per player (D1: 30, D2: 40); on C3 it is a no-op (every player
# has <= 20 analysed games) - the first run (TAG C3, 16:11-16:19) reproduced the C3 caches exactly. Set-model caches are copied from the
# TAG so the comparison isolates the GBM change.   bash experiments/run_cap.sh [TAG=D2]      output runs/cap_<TAG>.out
TAG=${1:-D2}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; date
for n in set setN; do [ -f data_proc/exp/qbig/${n}_${TAG}capk0_q0e.npy ] || cp data_proc/exp/qbig/${n}_${TAG}k0_q0e.npy data_proc/exp/qbig/${n}_${TAG}capk0_q0e.npy; done
QLOSS=cap nice $PY -I experiments/qset_big.py 0 0 e $TAG 2>&1 | grep -v Warning | cut -c1-250
nice $PY -I experiments/qbig_cmp.py 0 0 e C3 $TAG ${TAG}cap 2>&1 | grep -v Warning | cut -c1-250; date; echo CAP_DONE
