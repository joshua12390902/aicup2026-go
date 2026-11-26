#!/bin/bash
# Opponent channel + pooled extras in the production pipeline (src/qfeat.py version 2), for the 10 v5 pipelines:
#   opponent-side stackers cv_ABo{0..4} (random symmetry tables) and cv_ABfo{0..4} (fixed symmetry table), same seeds and folds as their pipeline;
#   question models agg_gbmO (uniform question sizes) and agg_gbmON (5/10/15/20) with --chan and --extras;
#   dry run on the fake test; test predictions on the features already extracted; blend -> submission_opp.csv (compare with submission_blendUN.csv).
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; F=data_proc/kata_gamesF.pkl; CK=runs/v5_policy/best.pt; KEEP='^(o_|n_moves$|color$|hd)'
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv); date
R=""; FX=""
for k in 0 1 2 3 4; do s=$([ $k = 0 ] && echo "" || echo r$k); R="$R runs/cv_AB${s}_v5"; FX="$FX runs/cv_ABf${s}_v5"
  [ -f runs/cv_ABo$k/meta.json ] || $PY -I src/stack_cv.py --name ABo$k --table $A --threads 6 --seed-start $k --feat-keep "$KEEP" 2>&1 | grep -E 'OOF single|Error' | cut -c1-120
  [ -f runs/cv_ABfo$k/meta.json ] || $PY -I src/stack_cv.py --name ABfo$k --table $F --threads 6 --seed-start $k --feat-keep "$KEEP" 2>&1 | grep -E 'OOF single|Error' | cut -c1-120
done; date; echo OPP_STACKERS_DONE
# first pipeline with the fold-crossed check (same question draws as the old models' check), then the dry run on the fake test
[ -f runs/cv_AB_v5/agg_gbmO_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_AB_v5 --table $A --seed 0 --chan runs/cv_ABo0 --extras --out-prefix agg_gbmO 2>&1 | grep -E 'fold-crossed|training questions|Error' | cut -c1-160
$PY -I src/predict_stack.py --tests data_proc/fake_test/rank_prediction_test_public.csv --stack runs/cv_AB_v5 --cnn-ckpt $CK --workdir data_proc/fake_test/work --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --agg-prefix agg_gbmO --out data_proc/fake_test/sub_opp.csv 2>&1 | tail -n 1 | cut -c1-200
$PY -I src/make_fake_test.py --score data_proc/fake_test/sub_opp.csv 2>&1 | tail -n 2 | cut -c1-200; date; echo DRYRUN_DONE
for k in 0 1 2 3 4; do s=$([ $k = 0 ] && echo "" || echo r$k)
  [ -f runs/cv_AB${s}_v5/agg_gbmO_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_AB${s}_v5 --table $A --seed $k --no-check --chan runs/cv_ABo$k --extras --out-prefix agg_gbmO 2>&1 | tail -n 1 | cut -c1-100
  [ -f runs/cv_AB${s}_v5/agg_gbmON_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_AB${s}_v5 --table $A --seed $k --no-check --chan runs/cv_ABo$k --extras --nset 5,10,15,20 --out-prefix agg_gbmON 2>&1 | tail -n 1 | cut -c1-100
  [ -f runs/cv_ABf${s}_v5/agg_gbmO_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_ABf${s}_v5 --table $F --seed $k --no-check --chan runs/cv_ABfo$k --extras --out-prefix agg_gbmO 2>&1 | tail -n 1 | cut -c1-100
  [ -f runs/cv_ABf${s}_v5/agg_gbmON_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_ABf${s}_v5 --table $F --seed $k --no-check --chan runs/cv_ABfo$k --extras --nset 5,10,15,20 --out-prefix agg_gbmON 2>&1 | tail -n 1 | cut -c1-100
done; date; echo QMODELS_DONE
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
for pre in agg_gbmO agg_gbmON; do
  [ -f submission_${pre}R_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $R --cnn-ckpt $CK --workdir data_proc/test_feats --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --agg-prefix $pre --out submission_${pre}R.csv 2>&1 | tail -n 1 | cut -c1-200
  [ -f submission_${pre}F_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $FX --cnn-ckpt $CK --workdir data_proc/test_featsF --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --agg-prefix $pre --out submission_${pre}F.csv 2>&1 | tail -n 1 | cut -c1-200
done; date
$PY -I src/blend_subs.py --probs submission_agg_gbmOR_probs.npz submission_agg_gbmOF_probs.npz submission_agg_gbmONR_probs.npz submission_agg_gbmONF_probs.npz --tests $T --stack runs/cv_AB_v5 --out submission_opp.csv | grep -v uniform
$PY -I experiments/diff_subs.py submission_blendUN.csv submission_opp.csv | cut -c1-140; date; echo OPPSUB_DONE
