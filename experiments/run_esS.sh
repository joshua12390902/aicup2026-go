#!/bin/bash
# 2026-11-11: single-colour TRAINING questions (mode S) on the D2 tables (40 games per player, so 15- and 20-game single-colour training questions exist;
# the earlier S evaluations used C3 / D1 with at most 10 / 15 games per colour). Evaluation = the D2 single-colour questions (same as mode es).
cd "$(dirname "$0")/.."; P="${PYTHON:-python} -I"
(date; nice $P experiments/qset_big.py 0 0 esS D2 D2; echo ESS_BASE_DONE; O=data_proc/exp/qbig; cp --update=none $O/gbm_D2k0_q0esSRD2.npy $O/gbm_D2mt0k0_q0esSRD2.npy; cp --update=none $O/gbmN_D2k0_q0esSRD2.npy $O/gbmN_D2mt0k0_q0esSRD2.npy
 QLOSS=mt0 MT_DROP=0 nice $P experiments/qset_big.py 0 0 esS D2 D2; echo ESS_MT0_DONE; date) > runs/esS.out 2>&1
