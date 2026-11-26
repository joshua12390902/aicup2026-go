#!/bin/bash
# Question models trained on test-like question sizes (src/fit_agg_gbm.py --nset 5,10,15,20, saved as agg_gbmN_s*.txt next to the uniform agg_gbm_s*.txt) for the
# 10 v5 pipelines (random symmetry cv_AB{,r1..r4}_v5, fixed symmetry cv_ABf{,r1..r4}_v5), then the test questions re-predicted on the features already extracted
# (--skip-kata; the CNN logits are recomputed, a few minutes) and the two sets blended: submission_blendN.csv. Compare with submission_blend.csv (uniform sizes).
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; F=data_proc/kata_gamesF.pkl; CK=runs/v5_policy/best.pt
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
R=""; FX=""; for k in 0 1 2 3 4; do s=$([ $k = 0 ] && echo "" || echo r$k); R="$R runs/cv_AB${s}_v5"; FX="$FX runs/cv_ABf${s}_v5"; done; date
for k in 0 1 2 3 4; do s=$([ $k = 0 ] && echo "" || echo r$k)
  [ -f runs/cv_AB${s}_v5/agg_gbmN_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_AB${s}_v5 --table $A --seed $k --no-check --nset 5,10,15,20 --out-prefix agg_gbmN 2>&1 | tail -n 1 | cut -c1-120
  [ -f runs/cv_ABf${s}_v5/agg_gbmN_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_ABf${s}_v5 --table $F --seed $k --no-check --nset 5,10,15,20 --out-prefix agg_gbmN 2>&1 | tail -n 1 | cut -c1-120
done; date
[ -f submission_nsetR_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $R --cnn-ckpt $CK --workdir data_proc/test_feats --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --agg-prefix agg_gbmN --out submission_nsetR.csv 2>&1 | tail -n 2 | cut -c1-200
[ -f submission_nsetF_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $FX --cnn-ckpt $CK --workdir data_proc/test_featsF --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --agg-prefix agg_gbmN --out submission_nsetF.csv 2>&1 | tail -n 2 | cut -c1-200
$PY -I src/blend_subs.py --probs submission_nsetR_probs.npz submission_nsetF_probs.npz --tests $T --stack runs/cv_AB_v5 --out submission_blendN.csv
$PY -I experiments/diff_subs.py submission_blend.csv submission_blendN.csv
date; echo NSET_DONE
