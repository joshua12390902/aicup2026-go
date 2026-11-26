#!/bin/bash
# After KataGo round C: v6 all-moves logits for the C tables, 5 + 5 stackers on A+B+C (v5 logits, v6 logits), paired comparison with the old
# all-moves stackers (experiments/roundc_cv.py), question models (uniform agg_gbm + test-like agg_gbmN), test predictions on the random-symmetry
# features already extracted, blends with the old fixed-symmetry pipelines: submission_C.csv (new v5 random 5 + old fixed 5),
# submission_CD.csv (+ new v6 random 5). Everything resumable.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
until grep -q ROUND_C3_DONE runs/chain_round_c.out 2>/dev/null; do sleep 300; done; date
for st in 1 2 3; do [ -f data_proc/cnn_logits_v6all_C$st.npz ] || GPU_FRAC=0.3 $PY -I src/cnn_game_logits.py --ckpt runs/v6_policy/best.pt --games data_proc/kata_gamesC$st.pkl --out data_proc/cnn_logits_v6all_C$st.npz --cap 0 --nproc 6 2>&1 | tail -n 1; done; date
T6="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl data_proc/kata_gamesC1.pkl data_proc/kata_gamesC2.pkl data_proc/kata_gamesC3.pkl"
C5=""; C6=""; for t in A B_val B_tr C1 C2 C3; do C5="$C5 data_proc/cnn_logits_v5all_$t.npz"; C6="$C6 data_proc/cnn_logits_v6all_$t.npz"; done
for k in 0 1 2 3 4; do
  [ -f runs/cv_ABCa${k}_v5/meta.json ] || $PY -I src/stack_cv.py --name ABCa${k}_v5 --table $T6 --cnn $C5 --threads 8 --seed-start $k 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
  [ -f runs/cv_ABCa${k}_v6/meta.json ] || $PY -I src/stack_cv.py --name ABCa${k}_v6 --table $T6 --cnn $C6 --threads 8 --seed-start $k 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
done; date
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/roundc_cv.py $s 2>&1 | grep -v -E 'Warning|var = '; done; date; echo ROUNDC_CV_DONE
for k in 0 1 2 3 4; do for v in v5 v6; do
  [ -f runs/cv_ABCa${k}_$v/agg_gbm_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_ABCa${k}_$v --table $T6 --seed $k --no-check 2>&1 | tail -n 1 | cut -c1-120
  [ -f runs/cv_ABCa${k}_$v/agg_gbmN_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_ABCa${k}_$v --table $T6 --seed $k --no-check --nset 5,10,15,20 --out-prefix agg_gbmN 2>&1 | tail -n 1 | cut -c1-120
done; done; date
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
S5="runs/cv_ABCa0_v5 runs/cv_ABCa1_v5 runs/cv_ABCa2_v5 runs/cv_ABCa3_v5 runs/cv_ABCa4_v5"; S6="runs/cv_ABCa0_v6 runs/cv_ABCa1_v6 runs/cv_ABCa2_v6 runs/cv_ABCa3_v6 runs/cv_ABCa4_v6"
for pre in agg_gbm agg_gbmN; do sfx=$([ $pre = agg_gbm ] && echo U || echo N)
  [ -f submission_C5${sfx}_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $S5 --cnn-ckpt runs/v5_policy/best.pt --workdir data_proc/test_feats --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --agg-prefix $pre --out submission_C5${sfx}.csv 2>&1 | tail -n 1 | cut -c1-200
  [ -f submission_C6${sfx}_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $S6 --cnn-ckpt runs/v6_policy/best.pt --workdir data_proc/test_feats --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --agg-prefix $pre --out submission_C6${sfx}.csv 2>&1 | tail -n 1 | cut -c1-200
done; date
$PY -I src/blend_subs.py --probs submission_C5U_probs.npz submission_C5N_probs.npz submission_fixed_probs.npz submission_nsetF_probs.npz --tests $T --stack runs/cv_AB_v5 --out submission_C.csv | grep -v uniform
$PY -I src/blend_subs.py --probs submission_C5U_probs.npz submission_C5N_probs.npz submission_C6U_probs.npz submission_C6N_probs.npz submission_fixed_probs.npz submission_nsetF_probs.npz --tests $T --stack runs/cv_AB_v5 --out submission_CD.csv | grep -v uniform
$PY -I experiments/diff_subs.py submission_blendUN.csv submission_C.csv | cut -c1-120; $PY -I experiments/diff_subs.py submission_blendUN.csv submission_CD.csv | cut -c1-120
date; echo ROUNDC_SUB_DONE
