#!/bin/bash
# Second extraction for test day, after scripts/test_day.sh: fixed NN symmetry, its 5 pipelines, then the average with the random-symmetry 5 pipelines.
#   bash scripts/test_day_fixed.sh [--fake]
# 5 + 5 pipelines on 3,411 simulated questions: micro 0.7266 / 0.7160 vs 0.7245 / 0.7149 for the 5 random ones alone (PLAN 2026-11-04).
# Writes submission_fixed.csv, submission_blend.csv, submission_blend_uniform.csv. Reruns continue from the saved KataGo shards.
set -u
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True KATA_CFG=an_fixed.cfg
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"
STACK="runs/cv_ABf_v5 runs/cv_ABfr1_v5 runs/cv_ABfr2_v5 runs/cv_ABfr3_v5 runs/cv_ABfr4_v5"; CKPT=runs/v5_policy/best.pt
if [ "${1:-}" = "--fake" ]; then
  FAKE=1; TESTS="data_proc/fake_test/rank_prediction_test_public.csv"; WORK=data_proc/fake_test/workF; OUT=data_proc/fake_test/sub_fixed.csv; FIRST=data_proc/fake_test/sub_test_day_probs.npz; BLEND=data_proc/fake_test/sub_blend.csv
else
  FAKE=0; TESTS=$(ls tests/rank_prediction_test_*.csv 2>/dev/null); WORK=data_proc/test_featsF; OUT=submission_fixed.csv; FIRST=submission_rank_probs.npz; BLEND=submission_blend.csv
fi
[ -z "$TESTS" ] && { echo "no test CSV in tests/"; exit 1; }
[ -f "$FIRST" ] || { echo "$FIRST missing: run scripts/test_day.sh first"; exit 1; }
for d in $STACK; do [ -f "$d/agg_gbm_s4.txt" ] || { echo "$d: question models missing"; exit 1; }; done
[ "$(cat $TESTS | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
date; echo "tests: $TESTS  cfg: $KATA_CFG  stack: $STACK  workdir: $WORK"
if pgrep -f 'src/train.py' > /dev/null; then echo "*** train.py still running: KataGo will be slower ***"; fi
T0=$(date +%s)
$PY -I src/predict_stack.py --tests $TESTS --stack $STACK --cnn-ckpt $CKPT --workdir $WORK --profiles $P --profiles2 --agg gbm_pool --prior-target natural --out $OUT 2>&1 | grep -vE '^ *[0-9]+/[0-9]+ games' | tail -n 8
echo "predict_stack: $(( ($(date +%s) - T0) / 60 )) min"
[ -f "$OUT" ] || { echo "*** no $OUT written ***"; exit 1; }
echo "== adversarial validation (fixed-symmetry training table vs this test table, cnn_ dropped) =="
$PY -I src/adv_val.py --train data_proc/kata_gamesF.pkl --test $WORK/test_table.pkl --threads 6 2>&1 | grep -E 'AUC|WARNING'
echo "== blend with the random-symmetry pipelines =="
$PY -I src/blend_subs.py --probs $FIRST ${OUT%.csv}_probs.npz --tests $TESTS --stack runs/cv_AB_v5 --out $BLEND
if [ $FAKE = 1 ]; then for f in $OUT $BLEND ${BLEND%.csv}_uniform.csv; do echo "$f"; $PY -I src/make_fake_test.py --score $f | grep score; done; fi
date; echo TEST_DAY_FIXED_DONE
