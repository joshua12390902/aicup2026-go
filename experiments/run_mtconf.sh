#!/bin/bash
# 2026-11-11 confirmation runs for the pre-registered blend form F* = GBM .25 + mt0 .75 (PLAN 2026-11-11 04:25): mt0 set models on four evaluations
# that had no mt0 cache before. Two chains in parallel on the GPU.
cd "$(dirname "$0")/.."; P="${PYTHON:-python} -I"; export QLOSS=mt0 MT_DROP=0
(date; nice $P experiments/qset_big.py 0 0 es C3; echo R1_DONE; nice $P experiments/qset_big.py 0 1 e C3; echo R3_DONE; date) > runs/mtconfA.out 2>&1 &
(date; nice $P experiments/qset_big.py 0 0 e D2; echo R2_DONE; nice $P experiments/qset_big.py 0 0 es D1 D1; echo R4_DONE; date) > runs/mtconfB.out 2>&1 &
wait; echo MTCONF_DONE > runs/mtconf.done
