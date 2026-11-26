#!/bin/bash
# 2026-11-18: fold-0 fusions of the data-size pilot (m2x60): fixed parameters with swapped weights, and refitted parameters
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11; PY="${PYTHON:-python} -I"; D=data_proc/exp/idnet
[ -f $D/oid_t25nbm12sx60t4_f0.npz ] || MID=m1,m2 MID_SWAP=m2:m2x60 MID_TTA=4 $PY experiments/idnet_nbfuse.py t25nbm12sx60t4 t2:384:6,t5 1.25 0 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_t25nbm12sx60t4_f0.out
[ -f $D/oid_t25nbm1x60t4_f0.npz ] || MID=m1,m2x60 MID_TTA=4 $PY experiments/idnet_nbfuse.py t25nbm1x60t4 t2:384:6,t5 1.25 0 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_t25nbm1x60t4_f0.out
date; echo FUSE_P1_DONE
