#!/bin/bash
# E16 self-distillation / player-level label refinement of the question-level set models (user request 2026-11-08 20:55; PLAN 21:10).
# QLOSS=sd experiments/qset_big.py 0 0 e C3: cross-fitted teachers (2 per held-out training fold) -> player posteriors -> students on
# (1 - a) one-hot + a teacher for a = 0.5 (primary), 0.3, 0.7; GBM caches reused from the base run. Then qbig_cmp and sd_cmp.
set -e; cd "$(dirname "$0")/.."; P=${PYTHON:-python}; export AICUP_PROC=$PWD/data_proc/v11
date; QLOSS=sd nice $P -I experiments/qset_big.py 0 0 e C3; echo SD_RUN_DONE; date
$P -I experiments/qbig_cmp.py 0 0 e C3 sd50 sd30 sd70
$P -I experiments/sd_cmp.py
echo SD_DONE
