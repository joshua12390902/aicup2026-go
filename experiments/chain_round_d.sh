#!/bin/bash
# KataGo round D (random symmetry, main net + 11 profiles): every player to 30, then 40 analysed games (experiments/select_round_d.py).
# Starts after the second test extraction (TEST2_DONE). After each stage: per-game table + v5 all-moves CNN logits.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; P2="15k 8k 6k 4k 3k 2k 1k 1d 3d 5d 7d"
until grep -q TEST2_DONE runs/chain_test2.out 2>/dev/null; do sleep 120; done; date
for st in 1 2; do
  $PY -I src/kata_features.py --keys data_proc/exp/keysD$st.pkl --profiles $P --out data_proc/kataD$st --skip-done > runs/kata_D$st.out 2>&1; date
  $PY -I src/stack_features.py --dirs data_proc/kataD$st --profiles $P2 --profiles2 --out data_proc/kata_gamesD$st.pkl 2>&1 | tail -n 2 | cut -c1-200
  GPU_FRAC=0.3 $PY -I src/cnn_game_logits.py --ckpt runs/v5_policy/best.pt --games data_proc/kata_gamesD$st.pkl --out data_proc/cnn_logits_v5all_D$st.npz --cap 0 --nproc 6 2>&1 | tail -n 1
  date; echo ROUND_D${st}_DONE
done
