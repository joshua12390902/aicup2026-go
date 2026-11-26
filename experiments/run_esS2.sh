#!/bin/bash
# 2026-11-11 05:32 pre-registered confirmation of single-colour training on D2 (PLAN): pipeline 1, question seed 1; mixed-colour training (es) and
# single-colour training (esS), base families and mt0. Two chains in parallel.
cd "$(dirname "$0")/.."; P="${PYTHON:-python} -I"; O=data_proc/exp/qbig
chain() { m=$1; (date; nice $P experiments/qset_big.py 1 1 $m D2 D2; echo ${m}_BASE_DONE; cp --update=none $O/gbm_D2k1_q1${m}RD2.npy $O/gbm_D2mt0k1_q1${m}RD2.npy; cp --update=none $O/gbmN_D2k1_q1${m}RD2.npy $O/gbmN_D2mt0k1_q1${m}RD2.npy
  QLOSS=mt0 MT_DROP=0 nice $P experiments/qset_big.py 1 1 $m D2 D2; echo ${m}_MT0_DONE; date) > runs/esS2_$m.out 2>&1; }
chain es & chain esS & wait; echo ESS2_DONE > runs/esS2.done
