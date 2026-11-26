#!/bin/bash
# E11 pilot: class-conditioned humanSL fine-tune (experiments/hsl_cpol.py) then the yardstick probe on val-player games.   runs/cpol.out
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}; date
nice $PY -I experiments/hsl_cpol.py train --name hsl_cpol --steps 12500 --bs 192 --every 2500 2>&1 | grep -v Warning | cut -c1-250
nice $PY -I experiments/hsl_cpol.py probe --name hsl_cpol 2>&1 | grep -v Warning | cut -c1-250; date; echo CPOL_DONE
