#!/bin/bash
# E03 (research/experiment_roadmap.md): one experimental pipeline bundling three small review items against C3:
#  (b) the per-move x_/y_/e_ features kept (A/B tables rebuilt from their shards, which do contain ent_human/rank_human for 11 profiles),
#  (a) an hd1_signed column (+1 target white in a HD1 game, -1 target black, 0 otherwise), (c) player folds with random_state=1.
# Tables are copies under data_proc/exp/v1 (production tables untouched); stackers cv_ABV1C3d0_v5 / cv_ABV1C3o0; harness qset_big 0 0 e V1C3.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; date
P2="15k 8k 6k 4k 3k 2k 1k 1d 3d 5d 7d"
for t in A B_val B_tr; do [ -f data_proc/exp/v1/kata_games$t.pkl ] || $PY -I src/stack_features.py --dirs data_proc/kata$t --profiles $P2 --profiles2 --out data_proc/exp/v1/kata_games$t.pkl 2>&1 | tail -n 1 | cut -c1-200; done
$PY -I - <<'PY'
import pandas as pd, numpy as np, os
for t in ('A', 'B_val', 'B_tr', 'C1', 'C2', 'C3'):
    src = f'data_proc/exp/v1/kata_games{t}.pkl' if t in ('A', 'B_val', 'B_tr') else f'data_proc/kata_games{t}.pkl'; d = pd.read_pickle(src)
    d['hd1_signed'] = np.where(d['hd'].values == 1, np.where(d['color'].values == 1, 1.0, -1.0), 0.0); d.to_pickle(f'data_proc/exp/v1/kata_games{t}.pkl')
    print(t, d.shape, 'x_/y_/e_ columns', sum(c.startswith(('x_', 'y_', 'e_', 'xopen_', 'xmid_', 'xend_', 'yopen_', 'ymid_', 'yend_')) for c in d.columns), flush=True)
PY
TB=""; CN=""; for t in A B_val B_tr C1 C2 C3; do TB="$TB data_proc/exp/v1/kata_games$t.pkl"; CN="$CN data_proc/cnn_logits_v5all_$t.npz"; done
KEEP='^(o_|y_|yopen_|ymid_|yend_|n_moves$|color$|hd)'
[ -f runs/cv_ABV1C3d0_v5/meta.json ] || nice -n 5 $PY -I src/stack_cv.py --name ABV1C3d0_v5 --table $TB --cnn $CN --threads 6 --seed-start 0 --fold-seed 1 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
[ -f runs/cv_ABV1C3o0/meta.json ] || nice -n 5 $PY -I src/stack_cv.py --name ABV1C3o0 --table $TB --threads 6 --seed-start 0 --fold-seed 1 --feat-keep "$KEEP" 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150
nice -n 5 $PY -I experiments/qset_big.py 0 0 e V1C3 2>&1 | grep -v "fold [0-9]:" | cut -c1-420
$PY -I experiments/qbig_cmp.py 0 0 e C3 V1C3 2>&1 | cut -c1-420
date; echo E03_DONE
