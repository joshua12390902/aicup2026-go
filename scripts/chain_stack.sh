#!/bin/bash
# Stacker rebuild, staged on what has finished (markers: logs/round_a.log ROUND_A_DONE, logs/round_b.log ROUND_B_DONE, runs/<cnn>.out DONE):
#  stage 1  round A + e18r_policy1  -> cv_A_e18r  (4 games/player only; pipeline check + fake-test dry run with the real KataGo passes)
#  stage 2  round B + e18r_policy1  -> cv_AB_e18r (val players 14 games -> agg_compare / agg_q2 on test-sized questions, fake test with lr_pool)
#  stage 3  round B + v5_policy     -> cv_AB_v5   (same, with the bigger CNN) -> pick the test-day stacker by agg_q2
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"
FAKE=data_proc/fake_test/rank_prediction_test_public.csv
logits() { # logits NAME CKPT TABLE -> data_proc/cnn_logits_<NAME>_<TABLE>.npz
  [ -f data_proc/cnn_logits_$1_$3.npz ] || $PY -I src/cnn_game_logits.py --ckpt $2 --games data_proc/kata_games$3.pkl --out data_proc/cnn_logits_$1_$3.npz --nproc 8 > runs/logits_$1_$3.out 2>&1
}
until grep -q ROUND_A_DONE logs/round_a.log && grep -q '^DONE e18r_policy1' runs/e18r_policy1.out; do sleep 120; done
date; echo "stage 1"
logits e18r runs/e18r_policy1/best.pt A
$PY -I src/stack_cv.py --name A_e18r --table data_proc/kata_gamesA.pkl --cnn data_proc/cnn_logits_e18r_A.npz --threads 6 > runs/cv_A_e18r.out 2>&1
$PY -I src/predict_stack.py --tests $FAKE --stack runs/cv_A_e18r --cnn-ckpt runs/e18r_policy1/best.pt --workdir data_proc/fake_test/work --profiles $P --profiles2 --agg lr_pool --prior-target natural --out data_proc/fake_test/sub_A_e18r.csv > runs/fake_A_e18r.out 2>&1
$PY -I src/make_fake_test.py --score data_proc/fake_test/sub_A_e18r.csv >> runs/fake_A_e18r.out 2>&1
date; echo STAGE1_DONE
until grep -q ROUND_B_DONE logs/round_b.log; do sleep 120; done
date; echo "stage 2"
logits e18r runs/e18r_policy1/best.pt B_val; logits e18r runs/e18r_policy1/best.pt B_tr
T="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"
$PY -I src/stack_cv.py --name AB_e18r --table $T --cnn data_proc/cnn_logits_e18r_A.npz data_proc/cnn_logits_e18r_B_val.npz data_proc/cnn_logits_e18r_B_tr.npz --threads 6 > runs/cv_AB_e18r.out 2>&1
$PY -I src/agg_compare.py runs/cv_AB_e18r > runs/agg_AB_e18r.out 2>&1
$PY -I src/agg_q2.py runs/cv_AB_e18r --table $T > runs/aggq2_AB_e18r.out 2>&1
$PY -I src/predict_stack.py --tests $FAKE --stack runs/cv_AB_e18r --cnn-ckpt runs/e18r_policy1/best.pt --workdir data_proc/fake_test/work --skip-kata --profiles $P --profiles2 --agg lr_pool --prior-target natural --out data_proc/fake_test/sub_AB_e18r.csv > runs/fake_AB_e18r.out 2>&1
$PY -I src/make_fake_test.py --score data_proc/fake_test/sub_AB_e18r.csv >> runs/fake_AB_e18r.out 2>&1
date; echo STAGE2_DONE
until grep -q '^DONE v5_policy' runs/v5_policy.out 2>/dev/null; do sleep 300; done
date; echo "stage 3"
logits v5 runs/v5_policy/best.pt A; logits v5 runs/v5_policy/best.pt B_val; logits v5 runs/v5_policy/best.pt B_tr
$PY -I src/stack_cv.py --name AB_v5 --table $T --cnn data_proc/cnn_logits_v5_A.npz data_proc/cnn_logits_v5_B_val.npz data_proc/cnn_logits_v5_B_tr.npz --threads 6 > runs/cv_AB_v5.out 2>&1
$PY -I src/agg_compare.py runs/cv_AB_v5 > runs/agg_AB_v5.out 2>&1
$PY -I src/agg_q2.py runs/cv_AB_v5 --table $T > runs/aggq2_AB_v5.out 2>&1
$PY -I src/predict_stack.py --tests $FAKE --stack runs/cv_AB_v5 --cnn-ckpt runs/v5_policy/best.pt --workdir data_proc/fake_test/work --skip-kata --profiles $P --profiles2 --agg lr_pool --prior-target natural --out data_proc/fake_test/sub_AB_v5.csv > runs/fake_AB_v5.out 2>&1
$PY -I src/make_fake_test.py --score data_proc/fake_test/sub_AB_v5.csv >> runs/fake_AB_v5.out 2>&1
date; echo STAGE3_DONE
