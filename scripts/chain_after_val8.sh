#!/bin/bash
# After the val-player extraction (pid 13363) finishes: build its table + CNN logits, then run the extra humanSL
# profiles (6k/3k/1k, human-only, new per-move stats) over all analysed training/val games into data_proc/kata_p3.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export AICUP_PROC=data_proc/v11
while kill -0 13363 2>/dev/null; do sleep 60; done
$PY -I src/stack_features.py --dirs data_proc/kata_val8 --profiles 15k 8k 4k 2k 1d 3d 5d 7d --out data_proc/kata_val8.pkl > runs/stack_features_val8.out 2>&1
$PY -I src/cnn_game_logits.py --ckpt runs/v4_libs_ema/best.pt --games data_proc/kata_val8.pkl --out data_proc/cnn_logits_v4_val8_v11.npz --nproc 8 > runs/cnn_logits_val8.out 2>&1
echo VAL8_TABLE_DONE
for K in data_proc/kata_games8.pkl data_proc/kata_games3.pkl data_proc/kata_val8.pkl; do
  $PY -I src/kata_features.py --keys $K --skip-done --main-model b18c384nbt-humanv0.bin.gz --skip-main --cfg analysis_shared.cfg \
    --profiles rank_6k rank_3k rank_1k --out data_proc/kata_p3 >> runs/kata_extract_p3.out 2>&1
done
echo CHAIN_VAL8_DONE
