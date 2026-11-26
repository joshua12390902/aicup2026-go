#!/bin/bash
# Helper for experiments/chain_dx_qset.sh <TAG>: the set-model test predictions (qsetN / qset x both test extractions) with exactly the
# chain's commands, in REVERSE order, so they can start as soon as the set models exist (before <TAG>SUB_DONE); the chain goes forward and
# skips every file that is already there. predict_stack only reads the work directory (it rewrites test_table.pkl with identical content).
#   bash experiments/help_dx_qsetpred.sh D1|D2
TAG=${1:-D1}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
S=""; for k in 0 1 2 3 4; do cv=runs/cv_AB${TAG}d${k}_v5; S="$S $cv"; until [ -f $cv/qset_meta.json ] && [ -f $cv/qsetN_meta.json ]; do sleep 30; done; done; date
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
for pre in qsetN qset; do for w in b ""; do
  [ -f submission_${pre}${TAG}${w}_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $S --cnn-ckpt runs/v5_policy/best.pt --workdir data_proc/test_feats$([ "$w" = b ] && echo 2) --skip-kata --profiles $P --profiles2 --agg qset --prior-target natural --agg-prefix $pre --out submission_${pre}${TAG}${w}.csv 2>&1 | grep -E 'pipelines|wrote|Error' | cut -c1-200
  date
done; done; echo HELP_QSETPRED_DONE
