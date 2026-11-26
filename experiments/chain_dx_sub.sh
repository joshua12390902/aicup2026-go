#!/bin/bash
# Round D data in the production pipeline (as experiments/chain_cx_sub.sh, one stage further).   bash experiments/chain_dx_sub.sh D1|D2
# Waits for that stage of KataGo round D, then: 5 full stackers cv_AB<TAG>d{k}_v5 and 5 opponent stackers cv_AB<TAG>o{k} on A+B+C+D*;
# paired comparison with the C3 pipeline (experiments/c1_cv.py ... C3); question models agg_gbmO / agg_gbmON; test predictions on both
# random-symmetry test extractions (data_proc/test_feats, data_proc/test_feats2); default blend D x2 (one per extraction) : C3 : C1 : fixed.
TAG=${1:-D1}; tag=$(echo $TAG | tr A-Z a-z); cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
until grep -q "ROUND_${TAG}_DONE" runs/chain_round_d.out 2>/dev/null; do sleep 300; done; date
case $TAG in D1) X="C1 C2 C3 D1";; D2) X="C1 C2 C3 D1 D2";; esac
TB="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; CN="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz"
for t in $X; do TB="$TB data_proc/kata_games$t.pkl"; CN="$CN data_proc/cnn_logits_v5all_$t.npz"; done
DROP='^(x_|y_|xopen_|xmid_|xend_|yopen_|ymid_|yend_|d_mle$|e_)'; KEEP='^(o_|n_moves$|color$|hd)'; S=""
for k in 0 1 2 3 4; do S="$S runs/cv_AB${TAG}d${k}_v5"
  [ -f runs/cv_AB${TAG}d${k}_v5/meta.json ] || $PY -I src/stack_cv.py --name AB${TAG}d${k}_v5 --table $TB --cnn $CN --threads 6 --seed-start $k --feat-drop "$DROP" 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
  [ -f runs/cv_AB${TAG}o${k}/meta.json ] || $PY -I src/stack_cv.py --name AB${TAG}o${k} --table $TB --threads 6 --seed-start $k --feat-keep "$KEEP" 2>&1 | grep -E 'OOF single|Error' | cut -c1-150
done; date; echo STACKERS_DONE
for s in 0 1; do echo "== seed $s"; $PY -I experiments/c1_cv.py $s $TAG d C3 2>&1 | grep --line-buffered -v Warning; done; date; echo CV_DONE
for k in 0 1 2 3 4; do
  [ -f runs/cv_AB${TAG}d${k}_v5/agg_gbmO_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_AB${TAG}d${k}_v5 --table $TB --seed $k --no-check --chan runs/cv_AB${TAG}o${k} --extras --out-prefix agg_gbmO 2>&1 | tail -n 1 | cut -c1-100
  [ -f runs/cv_AB${TAG}d${k}_v5/agg_gbmON_s4.txt ] || $PY -I src/fit_agg_gbm.py runs/cv_AB${TAG}d${k}_v5 --table $TB --seed $k --no-check --chan runs/cv_AB${TAG}o${k} --extras --nset 5,10,15,20 --out-prefix agg_gbmON 2>&1 | tail -n 1 | cut -c1-100
done; date; echo QMODELS_DONE
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
for pre in agg_gbmO agg_gbmON; do for w in "" b; do
  [ -f submission_${pre}${TAG}${w}_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $S --cnn-ckpt runs/v5_policy/best.pt --workdir data_proc/test_feats$([ "$w" = b ] && echo 2) --skip-kata --profiles $P --profiles2 --agg gbm_pool --prior-target natural --agg-prefix $pre --out submission_${pre}${TAG}${w}.csv 2>&1 | grep -E 'pipelines|wrote|Error' | cut -c1-200
done; done; date
$PY -I src/blend_subs.py --probs submission_agg_gbmO${TAG}_probs.npz submission_agg_gbmON${TAG}_probs.npz submission_agg_gbmO${TAG}b_probs.npz submission_agg_gbmON${TAG}b_probs.npz submission_agg_gbmOC3_probs.npz submission_agg_gbmONC3b_probs.npz submission_agg_gbmOC1_probs.npz submission_agg_gbmONC1_probs.npz submission_agg_gbmOF_probs.npz submission_agg_gbmONF_probs.npz --tests $T --stack runs/cv_AB_v5 --out submission_$tag.csv | grep -v uniform
$PY -I experiments/diff_subs.py submission_c3x.csv submission_$tag.csv | cut -c1-120; date; echo ${TAG}SUB_DONE
