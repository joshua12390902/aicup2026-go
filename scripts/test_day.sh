#!/bin/bash
# Test-day pipeline (2026-11-04).  README「常用流程 0/1」的檢查清單與產生提交檔，一次跑完。
#   bash scripts/test_day.sh [--fake] [STACK] [CKPT]
#     --fake : 用 data_proc/fake_test/ 乾跑並對 truth.csv 評分（測試集到之前先跑一次確認環境）
#     STACK  : 一個或多個 runs/cv_<name>，空白分隔要加引號（預設 cv_AB_v5 的 5 個 seed，各自預測後平均），CKPT 要配同一個 CNN（預設 runs/v5_policy/best.pt）
#   env SKIP_KATA=1 : 沿用 workdir 裡已抽好的 KataGo 特徵（重跑聚合、換 stacker 時用）
# 步驟：1 HD 標記  2 重複棋局比對  3 num_games 分布  4 GPU 是否被訓練占用  5 predict_stack（natural）
#       6 對抗驗證 adv_val  7 uniform 先驗版（--skip-kata，同一批特徵）
# 輸出：submission_rank.csv（natural）、submission_rank_uniform.csv；log 全部印到 stdout（建議 > runs/test_day.out）
set -u
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export AICUP_PROC=$PWD/data_proc/v11
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"
FAKE=0; if [ "${1:-}" = "--fake" ]; then FAKE=1; shift; fi
STACK=${1:-runs/cv_AB_v5 runs/cv_ABr1_v5 runs/cv_ABr2_v5 runs/cv_ABr3_v5 runs/cv_ABr4_v5}; CKPT=${2:-runs/v5_policy/best.pt}
AGG=${AGG:-gbm_pool}  # gbm_pool needs src/fit_agg_gbm.py models in the stacker dir; AGG=lr_pool is the logistic-regression fallback
if [ $FAKE = 1 ]; then
  TESTS="data_proc/fake_test/rank_prediction_test_public.csv"; WORK=data_proc/fake_test/work; OUT=data_proc/fake_test/sub_test_day.csv
else
  TESTS=$(ls tests/rank_prediction_test_*.csv 2>/dev/null); WORK=data_proc/test_feats; OUT=submission_rank.csv
fi
[ -z "$TESTS" ] && { echo "no test CSV in tests/"; exit 1; }
for d in $STACK; do [ -d "$d" ] || { echo "stacker $d missing"; exit 1; }; done
[ -f "$CKPT" ] || { echo "ckpt $CKPT missing"; exit 1; }
SKIP=""; [ "${SKIP_KATA:-0}" = 1 ] && SKIP="--skip-kata"
[ "$(echo $TESTS | wc -w)" = 1 ] && [ $FAKE = 0 ] && echo "*** only one rank test file: both public and private must be predicted (800 rows) ***"
date; echo "tests: $TESTS"; echo "agg: $AGG  stack: $STACK  ckpt: $CKPT  workdir: $WORK  skip_kata: ${SKIP_KATA:-0}"

echo "== 1. HD tags in test SGF =="
NHD=$(cat $TESTS | grep -o 'HD\[[0-9]*\]' | wc -l); echo "HD tags: $NHD"
if [ "$NHD" = 0 ]; then export AICUP_DETECT_HD=1; echo "*** no HD tags: AICUP_DETECT_HD=1 (hd_detect.py LightGBM detector) ***"; fi

echo "== 2. duplicate games vs training set =="
$PY -I src/dup_check.py --tests $TESTS 2>&1 | tail -n 14 | cut -c1-260

echo "== 3. questions / num_games distribution =="
$PY -I - $TESTS <<'PYEOF'
import sys, pandas as pd, numpy as np
for f in sys.argv[1:]:
    d = pd.read_csv(f); n = d['num_games'].values
    print(f"{f}: {len(d)} questions, {n.sum()} games, num_games mean {n.mean():.2f}", {int(k): int(v) for k, v in zip(*np.unique(n, return_counts=True))})
PYEOF

echo "== 4. GPU / training processes =="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
if pgrep -f 'src/train.py' > /dev/null; then echo "*** train.py still running: KataGo will be slower (README 清單第 3 點：kill worker + train.py) ***"; fi

echo "== 5. predict_stack (natural prior) =="
T0=$(date +%s)
$PY -I src/predict_stack.py --tests $TESTS --stack $STACK --cnn-ckpt $CKPT --workdir $WORK $SKIP \
  --profiles $P --profiles2 --agg $AGG --prior-target natural --out $OUT 2>&1 | grep -vE '^ *[0-9]+/[0-9]+ games' | tail -n 12
echo "predict_stack: $(( ($(date +%s) - T0) / 60 )) min"
[ -f "$OUT" ] || { echo "*** no $OUT written ***"; exit 1; }
echo "rows: $(($(wc -l < $OUT) - 1))"; $PY -I -c "import pandas as pd,sys; d=pd.read_csv(sys.argv[1]); print(d.iloc[:, -1].value_counts().sort_index().to_dict())" $OUT

echo "== 6. adversarial validation (train tables vs test table, cnn_ dropped) =="
TR=""; for t in data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl; do [ -f $t ] && TR="$TR $t"; done
$PY -I src/adv_val.py --train $TR --test $WORK/test_table.pkl --threads 6 2>&1 | grep -E 'AUC|WARNING' 
echo "(AUC ~0.5 正常；同表隨機對半 0.503、不同抽取輪次 0.528；>0.6 代表解析或 KataGo 設定前後不一致)"

echo "== 7. uniform-prior variant (same features) =="
OUT2=${OUT%.csv}_uniform.csv
$PY -I src/predict_stack.py --tests $TESTS --stack $STACK --cnn-ckpt $CKPT --workdir $WORK --skip-kata \
  --profiles $P --profiles2 --agg $AGG --prior-target uniform --out $OUT2 2>&1 | tail -n 2
$PY -I - $OUT $OUT2 <<'PYEOF'
import sys, pandas as pd
a, b = (pd.read_csv(f) for f in sys.argv[1:3]); same = (a.iloc[:, -1].values == b.iloc[:, -1].values).mean()
print(f"natural vs uniform: identical answers {same:.3f}")
PYEOF
if [ $FAKE = 1 ]; then echo "== fake-test score =="; $PY -I src/make_fake_test.py --score $OUT | grep score; $PY -I src/make_fake_test.py --score $OUT2 | grep score; fi
date; echo TEST_DAY_DONE
