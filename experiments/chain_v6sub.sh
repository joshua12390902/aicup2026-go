#!/bin/bash
# v6 into the submission: question models for the 5 random-symmetry v6 stackers, 5 fixed-symmetry v6 stackers + their question models,
# v6 predictions on the test features already extracted (random and fixed), 4-file blend (v5 random 5, v5 fixed 5, v6 random 5, v6 fixed 5).
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; F=data_proc/kata_gamesF.pkl; C="data_proc/cnn_logits_v6all_A.npz data_proc/cnn_logits_v6all_B_val.npz data_proc/cnn_logits_v6all_B_tr.npz"
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
for k in 0 1 2 3 4; do [ -f runs/cv_ABa${k}_v6/agg_gbm_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_ABa${k}_v6 --table $A --seed $k --no-check 2>&1 | tail -n 1 | cut -c1-120; done; date
for k in 0 1 2 3 4; do [ -f runs/cv_ABfa${k}_v6/meta.json ] || $PY -I src/stack_cv.py --name ABfa${k}_v6 --table $F --cnn $C --threads 6 --seed-start $k --feat-drop '^(x_|y_|xopen_|xmid_|xend_|d_mle$|e_)' 2>&1 | grep -E 'OOF single|Error' | cut -c1-150; [ -f runs/cv_ABfa${k}_v6/agg_gbm_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_ABfa${k}_v6 --table $F --seed $k --no-check 2>&1 | tail -n 1 | cut -c1-120; done; date
R="runs/cv_ABa0_v6 runs/cv_ABa1_v6 runs/cv_ABa2_v6 runs/cv_ABa3_v6 runs/cv_ABa4_v6"; FX="runs/cv_ABfa0_v6 runs/cv_ABfa1_v6 runs/cv_ABfa2_v6 runs/cv_ABfa3_v6 runs/cv_ABfa4_v6"
[ -f submission_v6r_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $R --cnn-ckpt runs/v6_policy/best.pt --workdir data_proc/test_feats --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --out submission_v6r.csv 2>&1 | tail -n 2 | cut -c1-200
[ -f submission_v6f_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $FX --cnn-ckpt runs/v6_policy/best.pt --workdir data_proc/test_featsF --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --out submission_v6f.csv 2>&1 | tail -n 2 | cut -c1-200
$PY -I src/blend_subs.py --probs submission_rank_probs.npz submission_fixed_probs.npz submission_v6r_probs.npz submission_v6f_probs.npz --tests $T --stack runs/cv_AB_v5 --out submission_blend4.csv
date; echo V6SUB_DONE
