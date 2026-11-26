#!/bin/bash
# After the full fixed-symmetry re-extraction: table in the same row order as cv_AB_v5, stacker with the same 349 features, paired comparison on identical questions.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
until grep -q FIX_EXTRACT_DONE runs/kataF.out 2>/dev/null; do sleep 60; done; date
if [ ! -f data_proc/kata_gamesF.pkl ]; then
  $PY -I src/stack_features.py --dirs data_proc/kataF --profiles 15k 8k 6k 4k 3k 2k 1k 1d 3d 5d 7d --profiles2 --out data_proc/kata_gamesF_raw.pkl 2>&1 | tail -n 1 | cut -c1-120
  $PY -I -c "
import pandas as pd
k = pd.read_pickle('data_proc/exp/keys_all.pkl')['key'].tolist(); d = pd.read_pickle('data_proc/kata_gamesF_raw.pkl'); assert d['key'].is_unique; print(len(d), 'of', len(k), 'games'); d.set_index('key').loc[k].reset_index().to_pickle('data_proc/kata_gamesF.pkl')"
fi
C="data_proc/cnn_logits_v5_A.npz data_proc/cnn_logits_v5_B_val.npz data_proc/cnn_logits_v5_B_tr.npz"
[ -f runs/cv_ABf_v5/meta.json ] || $PY -I src/stack_cv.py --name ABf_v5 --table data_proc/kata_gamesF.pkl --cnn $C --threads 8 --feat-drop '^(x_|y_|xopen_|xmid_|xend_|d_mle$|e_)' 2>&1 | tail -n 16 | cut -c1-190
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/pair_cv.py $s base=runs/cv_AB_v5 fixed=runs/cv_ABf_v5+tab=data_proc/kata_gamesF.pkl 2>&1 | grep -v -E 'Warning|var = '; done
date; echo CHAIN_FIX_DONE
