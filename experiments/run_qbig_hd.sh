#!/bin/bash
# big evaluation with test-like handicap (no handicap >= 2 games in the questions): standard training, then handicap-matched training
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
for m in e te; do $PY -I experiments/qset_big.py 0 0 $m > runs/qbig_0$m.out 2>&1; echo "== mode $m"; grep -E '^(/|runs/cv|GBM|set)' runs/qbig_0$m.out | cut -c1-330; done; echo QBIG_HD_DONE
