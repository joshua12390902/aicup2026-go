#!/bin/bash
# After the 6k/3k/1k human-only pass finishes: build 11-profile tables (handicap rows from kata_hdfix + kata_p3) and run the CV stacker.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
until grep -q CHAIN_VAL8_DONE runs/chain_after_val8.out; do sleep 120; done
P3="--profiles3 6k 3k 1k --fix-dirs data_proc/kata_hdfix data_proc/kata_p3 --fix-profiles 15k 8k 4k 2k 1d 3d 5d 7d --fix-profiles2 6k 3k 1k"
$PY -I src/stack_features.py --dirs data_proc/kata data_proc/kata2 data_proc/kata_p3 --profiles 8k 1d 5d --profiles2 15k 4k 2k 3d 7d $P3 --out data_proc/kata_games8p.pkl > runs/stack_features8p.out 2>&1
$PY -I src/stack_features.py --dirs data_proc/kata3 data_proc/kata_p3 --profiles 15k 8k 4k 2k 1d 3d 5d 7d --profiles2 6k 3k 1k --fix-dirs data_proc/kata_hdfix data_proc/kata_p3 --fix-profiles 15k 8k 4k 2k 1d 3d 5d 7d --fix-profiles2 6k 3k 1k --out data_proc/kata_games3p.pkl > runs/stack_features3p.out 2>&1
$PY -I src/stack_features.py --dirs data_proc/kata_val8 data_proc/kata_p3 --profiles 15k 8k 4k 2k 1d 3d 5d 7d --profiles2 6k 3k 1k --out data_proc/kata_val8p.pkl > runs/stack_features_val8p.out 2>&1
$PY -I src/stack_cv.py --name k8r3v_p3 --table data_proc/kata_games8p.pkl data_proc/kata_games3p.pkl data_proc/kata_val8p.pkl --cnn data_proc/cnn_logits_v4_v11.npz data_proc/cnn_logits_v4_r3_v11.npz data_proc/cnn_logits_v4_val8_v11.npz --threads 6 > runs/cv_k8r3v_p3.out 2>&1
echo CHAIN_P3_DONE
