#!/bin/bash
# E02 (H3, research/experiment_roadmap.md; approved by the user 2026-11-07 16:45): the 92,273 round-C games (C1+C2+C3) re-extracted with
# FIXED symmetry (katago/an_fixed.cfg, nnRandomize=false; main net + 11 human profiles in one pass, as round C) -> data_proc/kataFC ->
# data_proc/kata_gamesFC.pkl (rows in the C1+C2+C3 order) -> pipeline 0 of the fixed-symmetry C3 analogue: full stacker cv_ABFC3d0_v5 and
# opponent stacker cv_ABFC3o0 on kata_gamesF.pkl (A+B fixed, 55,706 games) + kata_gamesFC.pkl, same CNN logits / feature rules as
# chain_cx_sub.sh C3 -> qset_big.py 0 0 e FC3 (same 15,648 evaluation questions as C3) -> qbig_cmp 0 0 e C3 FC3 (and with D2).
# Waits for the humanSL metadata probe (E01) to free the GPU. ~13 GPU hours at full speed.          output runs/e02.out
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; P2="15k 8k 6k 4k 3k 2k 1k 1d 3d 5d 7d"
until grep -q "HSL_META_DONE\|Traceback" runs/hsl_meta.out 2>/dev/null; do sleep 300; done; date
[ -f data_proc/exp/keysFC.pkl ] || $PY -I -c "
import pandas as pd; k = pd.concat([pd.read_pickle(f'data_proc/exp/keysC{i}.pkl') for i in (1, 2, 3)], ignore_index=True); assert k['key'].is_unique; k.to_pickle('data_proc/exp/keysFC.pkl'); print(len(k), 'keys')"
nice $PY -I src/kata_features.py --keys data_proc/exp/keysFC.pkl --cfg an_fixed.cfg --profiles $P --out data_proc/kataFC --skip-done > runs/kata_FC.out 2>&1; date; tail -n 1 runs/kata_FC.out | cut -c1-120; echo E02_EXTRACT_DONE
if [ ! -f data_proc/kata_gamesFC.pkl ]; then
  nice $PY -I src/stack_features.py --dirs data_proc/kataFC --profiles $P2 --profiles2 --out data_proc/kata_gamesFC_raw.pkl 2>&1 | tail -n 2 | cut -c1-200
  $PY -I -c "
import pandas as pd
k = pd.read_pickle('data_proc/exp/keysFC.pkl')['key'].tolist(); d = pd.read_pickle('data_proc/kata_gamesFC_raw.pkl'); assert d['key'].is_unique; print(len(d), 'of', len(k), 'games')
c = pd.concat([pd.read_pickle(f'data_proc/kata_gamesC{i}.pkl') for i in (1, 2, 3)]); assert set(c['key']) == set(d['key']), 'FC must hold exactly the round-C games'
d.set_index('key').loc[k].reset_index().to_pickle('data_proc/kata_gamesFC.pkl')"
fi; date; echo E02_TABLE_DONE
TB="data_proc/kata_gamesF.pkl data_proc/kata_gamesFC.pkl"; CN="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz data_proc/cnn_logits_v5all_C1.npz data_proc/cnn_logits_v5all_C2.npz data_proc/cnn_logits_v5all_C3.npz"
DROP='^(x_|y_|xopen_|xmid_|xend_|yopen_|ymid_|yend_|d_mle$|e_)'; KEEP='^(o_|n_moves$|color$|hd)'
[ -f runs/cv_ABFC3d0_v5/meta.json ] || nice $PY -I src/stack_cv.py --name ABFC3d0_v5 --table $TB --cnn $CN --threads 6 --seed-start 0 --feat-drop "$DROP" 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
[ -f runs/cv_ABFC3o0/meta.json ] || nice $PY -I src/stack_cv.py --name ABFC3o0 --table $TB --threads 6 --seed-start 0 --feat-keep "$KEEP" 2>&1 | grep -E 'OOF single|Error' | cut -c1-150
$PY -I -c "
import json; a = json.load(open('runs/cv_ABC3d0_v5/meta.json'))['features']; b = json.load(open('runs/cv_ABFC3d0_v5/meta.json'))['features']; print(len(a), len(b), 'features; same:', a == b)"
date; echo E02_STACKERS_DONE
nice $PY -I experiments/qset_big.py 0 0 e FC3 2>&1 | grep -v Warning | cut -c1-250
nice $PY -I experiments/qbig_cmp.py 0 0 e C3 FC3 2>&1 | grep -v Warning | cut -c1-250
nice $PY -I experiments/qbig_cmp.py 0 0 e C3 D2 FC3 2>&1 | grep -v Warning | cut -c1-250; date; echo E02_DONE
