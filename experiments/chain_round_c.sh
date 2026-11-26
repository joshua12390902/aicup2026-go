#!/bin/bash
# KataGo round C (random symmetry, main net + 11 human profiles in one pass): every player brought to 10, then 15, then 20 analysed games
# (experiments/select_round_c.py). Waits until the v7 chain has its logits (GPU free). After each stage: per-game table + v5 all-moves CNN logits.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; P2="15k 8k 6k 4k 3k 2k 1k 1d 3d 5d 7d"
until [ -f data_proc/cnn_logits_v7all_B_tr.npz ]; do sleep 300; done; date
for st in 1 2 3; do
  $PY -I src/kata_features.py --keys data_proc/exp/keysC$st.pkl --profiles $P --out data_proc/kataC$st --skip-done > runs/kata_C$st.out 2>&1; date
  $PY -I src/stack_features.py --dirs data_proc/kataC$st --profiles $P2 --profiles2 --out data_proc/kata_gamesC$st.pkl 2>&1 | tail -n 2 | cut -c1-200
  GPU_FRAC=0.3 $PY -I src/cnn_game_logits.py --ckpt runs/v5_policy/best.pt --games data_proc/kata_gamesC$st.pkl --out data_proc/cnn_logits_v5all_C$st.npz --cap 0 --nproc 6 2>&1 | tail -n 1
  date; echo ROUND_C${st}_DONE
done
