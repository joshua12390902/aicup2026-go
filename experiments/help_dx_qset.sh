#!/bin/bash
# Helper for experiments/chain_dx_qset.sh <TAG>: fits the question-level set models (qset, qsetN) of the given pipelines with exactly the
# chain's commands as soon as their stackers exist; the chain skips a pipeline whose qset_meta.json / qsetN_meta.json exists.
#   bash experiments/help_dx_qset.sh D1|D2 "4 3"       (start it before <TAG>SUB_DONE; one instance per GPU slot, disjoint pipeline lists)
TAG=${1:-D1}; KS=${2:-"4 3"}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
case $TAG in D1) X="C1 C2 C3 D1";; D2) X="C1 C2 C3 D1 D2";; esac
TB="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; for t in $X; do TB="$TB data_proc/kata_games$t.pkl"; done; date
for k in $KS; do cv=runs/cv_AB${TAG}d${k}_v5
  until [ -f $cv/meta.json ] && [ -f runs/cv_AB${TAG}o$k/meta.json ]; do sleep 30; done
  [ -f $cv/qset_meta.json ] || $PY -I src/fit_qset.py $cv --table $TB --chan runs/cv_AB${TAG}o$k --seeds 5 --seed $k 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  [ -f $cv/qsetN_meta.json ] || $PY -I src/fit_qset.py $cv --table $TB --chan runs/cv_AB${TAG}o$k --seeds 5 --seed $k --nset 5,10,15,20 --out-prefix qsetN 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  date
done; echo "HELP_QSET_DONE $KS"
