#!/bin/bash
# variants of the question-level set model (experiments/qset.py), two question seeds each
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
run() { n=$1; s=$2; shift 2; [ -f data_proc/exp/qset_C3_s${s}_$n.npy ] || $PY -I experiments/qset.py $s --name $n "$@" > runs/qset_${n}_$s.out 2>&1; echo "== $n seed $s: $*"; grep -E '^(question GBM |set model|mean of both)' runs/qset_${n}_$s.out | cut -c1-330; }
run base 1
run small 0 --d 64 --layers 1 --lr 1e-3 --steps 2000 --every 100 --drop 0.2
run ds 0 --d 128 --layers 0 --lr 1e-3 --steps 3000 --every 100 --drop 0.2
run noise 0 --lr 1e-3 --steps 2500 --every 100 --drop 0.2 --noise 0.3
run tl 0 --lr 1e-3 --steps 2000 --every 100 --drop 0.2 --nset testlike
echo QSET_VARIANTS_DONE
