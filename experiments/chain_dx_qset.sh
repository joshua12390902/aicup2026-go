#!/bin/bash
# After experiments/chain_dx_sub.sh <TAG>: question-level set models for the round-D pipelines (both sets, as chain_qset_sub.sh), their
# predictions on both test extractions, and the blend of everything:
#   per model family (question GBMs x (1 - W), set models x W) the groups D* (4 files: two question-model sets x two test extractions),
#   C3 (4 files), C1 (2 files), fixed (2 files) with group weights GW.     bash experiments/chain_dx_qset.sh D1|D2 [W=0.5] ["2 1 1 1"]
#   For D2 the groups are D2, D1 (4 files, from the D1 run of this script), C3, C1, fixed with default weights "2 1 1 1 1".
TAG=${1:-D1}; W=${2:-0.5}; GW=${3:-$([ "${1:-D1}" = D2 ] && echo "2 1 1 1 1" || echo "2 1 1 1")}; tag=$(echo $TAG | tr A-Z a-z); cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
until grep -q "${TAG}SUB_DONE" runs/chain_dx_${TAG}.out 2>/dev/null && grep -q QSET_SUB_DONE runs/chain_qset_sub.out 2>/dev/null; do sleep 300; done; date
case $TAG in D1) X="C1 C2 C3 D1";; D2) X="C1 C2 C3 D1 D2";; esac
TB="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"; for t in $X; do TB="$TB data_proc/kata_games$t.pkl"; done; S=""
for k in 0 1 2 3 4; do cv=runs/cv_AB${TAG}d${k}_v5; S="$S $cv"
  [ -f $cv/qset_meta.json ] || $PY -I src/fit_qset.py $cv --table $TB --chan runs/cv_AB${TAG}o$k --seeds 5 --seed $k 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
  [ -f $cv/qsetN_meta.json ] || $PY -I src/fit_qset.py $cv --table $TB --chan runs/cv_AB${TAG}o$k --seeds 5 --seed $k --nset 5,10,15,20 --out-prefix qsetN 2>&1 | grep -v Warning | tail -n 1 | cut -c1-160
done; date; echo QSET_MODELS_DONE
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; T=$(ls tests/rank_prediction_test_*.csv)
[ "$(cat $T | grep -o 'HD\[[0-9]*\]' | wc -l)" = 0 ] && { export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 ***"; }
for pre in qset qsetN; do for w in "" b; do
  [ -f submission_${pre}${TAG}${w}_probs.npz ] || $PY -I src/predict_stack.py --tests $T --stack $S --cnn-ckpt runs/v5_policy/best.pt --workdir data_proc/test_feats$([ "$w" = b ] && echo 2) --skip-kata --profiles $P --profiles2 --agg qset --prior-target natural --agg-prefix $pre --out submission_${pre}${TAG}${w}.csv 2>&1 | grep -E 'pipelines|wrote|Error' | cut -c1-200
done; done; date
ARGS=$($PY -I - "$TAG" "$W" $GW <<'PYEOF'
import sys
tag, W, gw = sys.argv[1], float(sys.argv[2]), [float(v) for v in sys.argv[3:]]; files, wts = [], []
groups = [[f'{tag}', f'{tag}b']] + ([['D1', 'D1b']] if tag == 'D2' else []) + [['C3', 'C3b'], ['C1'], ['F']]
assert len(gw) == len(groups), f'{len(groups)} groups need {len(groups)} weights'
for fam, pres, wf in (('gbm', ['agg_gbmO', 'agg_gbmON'], 1 - W), ('set', ['qset', 'qsetN'], W)):
    for names, g in zip(groups, gw):
        fs = [f'submission_{p}{n}_probs.npz' for n in names for p in pres]; files += fs; wts += [wf * g / sum(gw) / len(fs)] * len(fs)
print('--probs', ' '.join(files), '--weights', ' '.join(f'{w:.6f}' for w in wts))
PYEOF
)
$PY -I src/blend_subs.py $ARGS --tests $T --stack runs/cv_AB_v5 --out submission_${tag}q.csv | grep -v uniform
$PY -I experiments/diff_subs.py submission_c3x.csv submission_${tag}q.csv | cut -c1-120; $PY -I experiments/diff_subs.py submission_qs.csv submission_${tag}q.csv | cut -c1-120; date; echo ${TAG}QSET_DONE
