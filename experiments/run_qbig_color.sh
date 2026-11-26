#!/bin/bash
# Same-colour questions (as the test): question models trained on mixed-colour questions (production) against trained on same-colour
# questions, both evaluated on the same same-colour evaluation questions (handicap <= 1 games).   bash experiments/run_qbig_color.sh [TAG=C3] [REF=C3] [k=0]
TAG=${1:-C3}; REF=${2:-C3}; K=${3:-0}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
SUF=$([ $REF = C3 ] && echo "" || echo R$REF)
for m in es esS; do nice -n 10 $PY -I experiments/qset_big.py 0 $K $m $TAG $REF 2>&1 | grep --line-buffered -v Warning | grep --line-buffered -E 'evaluation questions|^GBM both' | cut -c1-330; date; done
$PY -I experiments/qbig_any.py 0 $K $TAG/es$SUF $TAG/esS$SUF | cut -c1-300; echo QBIG_COLOR_${TAG}_DONE
