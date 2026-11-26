#!/bin/bash
# After the v1.1 parse: hd.npy, default-path symlinks, player split, then smoke tests of every stage on the rebuilt code.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export AICUP_PROC=$PWD/data_proc/v11 GPU_FRAC=0.3 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f src/parse_sgf.py >/dev/null; do sleep 5; done
$PY -I -c "import numpy as np; g=np.load('data_proc/v11/games.npz'); np.save('data_proc/v11/hd.npy', g['hd']); print('hd.npy', g['hd'].shape)"
for f in games.npz moves.npy cap_move.npy cap_pt.npy players.csv hd.npy; do ln -sfn v11/$f data_proc/$f; done
echo "== make_split"; $PY -I src/make_split.py 2>&1 | tail -3
[ -f data_proc/split.npz ] && [ ! -e data_proc/v11/split.npz ] && ln -sfn ../split.npz data_proc/v11/split.npz
[ -f data_proc/v11/split.npz ] && [ ! -e data_proc/split.npz ] && ln -sfn v11/split.npz data_proc/split.npz
ls -la data_proc data_proc/v11 | grep -v total
echo "== kata smoke (30 games, main + 11 profiles, exclusive GPU)"; date
$PY -I src/kata_features.py --games-per-player 1 --limit 30 --profiles rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d --out data_proc/smoke_kata 2>&1 | tail -6
date
echo "== train smoke"; $PY -I src/train.py --name smoke --ch 32 --blocks 2 --epochs 1 --steps 20 --bags 8 --games-min 1 --games-max 4 --moves 16 --workers 4 --eval-queries 40 --eval-cap 16 --use-opp --libs --policy-w 1 2>&1 | tail -4
echo "== stack_features smoke"; $PY -I src/stack_features.py --dirs data_proc/smoke_kata --profiles 15k 8k 6k 4k 3k 2k 1k 1d 3d 5d 7d --profiles2 --out data_proc/smoke_table.pkl 2>&1 | tail -3
$PY -I -c "import pandas as pd; t=pd.read_pickle('data_proc/smoke_table.pkl'); print('table', t.shape, 'hd counts', t.hd.value_counts().to_dict())"
echo "== cnn_game_logits smoke"; $PY -I src/cnn_game_logits.py --ckpt runs/smoke/best.pt --games data_proc/smoke_table.pkl --out data_proc/smoke_cnn.npz --cap 16 --nproc 4 2>&1 | tail -2
$PY -I -c "import numpy as np; c=np.load('data_proc/smoke_cnn.npz'); print({k: c[k].shape for k in c.files})"
echo SMOKE_DONE
