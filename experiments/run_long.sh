#!/bin/bash
# 2026-11-11: score as a function of the number of games beyond 20 (question sizes 5/10/20/30/40 on the D2 tables, mixed colours): how much a question
# would gain if more games of the same player were available. Base families, then mt0. Also a default run on C3 as a regression check of the QS patch.
cd "$(dirname "$0")/.."; P="${PYTHON:-python} -I"; O=data_proc/exp/qbig
(date; nice $P experiments/qset_big.py 0 0 e C3 | tail -3; echo REGRESSION_DONE
 QS=5,10,20,30,40 nice $P experiments/qset_big.py 0 0 e D2 D2; echo LONG_BASE_DONE; cp --update=none $O/gbm_D2k0_q0eRD2Z40.npy $O/gbm_D2mt0k0_q0eRD2Z40.npy; cp --update=none $O/gbmN_D2k0_q0eRD2Z40.npy $O/gbmN_D2mt0k0_q0eRD2Z40.npy
 QS=5,10,20,30,40 QLOSS=mt0 MT_DROP=0 nice $P experiments/qset_big.py 0 0 e D2 D2; echo LONG_MT0_DONE; date) > runs/long.out 2>&1
