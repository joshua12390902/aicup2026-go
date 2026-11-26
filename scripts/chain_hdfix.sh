#!/bin/bash
# After the handicap re-extraction of the round-1/2 keys finishes: re-extract the round-3 handicap games, rebuild both
# feature tables with the fixed rows + HD features, wait for the v1.1 CNN logits, retrain the balanced stacker and calibrate.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export AICUP_PROC=data_proc/v11
while kill -0 32315 2>/dev/null; do sleep 60; done
\$PY -I src/stack_features.py --dirs data_proc/kata data_proc/kata2 --profiles 8k 1d 5d --profiles2 15k 4k 2k 3d 7d --fix-dirs data_proc/kata_hdfix --out data_proc/kata_games8f.pkl > runs/stack_features8f.out 2>&1
\$PY -I src/stack_features.py --dirs data_proc/kata3 --profiles 15k 8k 4k 2k 1d 3d 5d 7d --fix-dirs data_proc/kata_hdfix --out data_proc/kata_games3f.pkl > runs/stack_features3f.out 2>&1
until grep -q LOGITS_DONE runs/cnn_logits_v11.out; do sleep 30; done
\$PY -I src/stack.py --name k8f_bal --table data_proc/kata_games8f.pkl --cnn data_proc/cnn_logits_v4_v11.npz --balance > runs/stack_k8f_bal.out 2>&1
\$PY -I src/stack.py --name k8r3f_bal --table data_proc/kata_games8f.pkl data_proc/kata_games3f.pkl --cnn data_proc/cnn_logits_v4_v11.npz data_proc/cnn_logits_v4_r3_v11.npz --eval-keys data_proc/kata_games.pkl --balance > runs/stack_k8r3f_bal.out 2>&1
\$PY -I src/stack.py --name k8f --table data_proc/kata_games8f.pkl --cnn data_proc/cnn_logits_v4_v11.npz > runs/stack_k8f.out 2>&1
\$PY -I src/calibrate.py runs/stack_k8f_bal/val_group_probs.npz --balanced > runs/calib_k8f_bal.out 2>&1
echo CHAIN_HDFIX_DONE
