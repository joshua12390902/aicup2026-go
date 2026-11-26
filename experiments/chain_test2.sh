#!/bin/bash
# Second random-symmetry KataGo extraction of the test games (data_proc/test_feats2), predicted with the new C3 pipelines (both question-model
# sets); averaging the two extractions averages the engine's feature noise on the test side, as random + fixed did for the old pipelines.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv); S="runs/cv_ABC3d0_v5 runs/cv_ABC3d1_v5 runs/cv_ABC3d2_v5 runs/cv_ABC3d3_v5 runs/cv_ABC3d4_v5"; date
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags ***"; }
[ -f submission_agg_gbmOC3b_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $S --cnn-ckpt runs/v5_policy/best.pt --workdir data_proc/test_feats2 --profiles $P --profiles2 --agg gbm_pool --prior-target natural --agg-prefix agg_gbmO --out submission_agg_gbmOC3b.csv 2>&1 | grep -E 'kata features|pipelines|wrote|Error' | cut -c1-200
[ -f submission_agg_gbmONC3b_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $S --cnn-ckpt runs/v5_policy/best.pt --workdir data_proc/test_feats2 --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --agg-prefix agg_gbmON --out submission_agg_gbmONC3b.csv 2>&1 | grep -E 'pipelines|wrote|Error' | cut -c1-200
date; echo TEST2_DONE
