#!/bin/bash
# kata_val8 was extracted before the handicap fix: re-extract its HD>=2 games with stones placed, rebuild its table, rerun the CV stacker.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export AICUP_PROC=data_proc/v11
$PY -I src/kata_features.py --keys data_proc/kata_val8.pkl --only-hd2 --skip-done --cfg analysis_shared.cfg --profiles rank_15k rank_8k rank_4k rank_2k rank_1d rank_3d rank_5d rank_7d --out data_proc/kata_hdfix > runs/kata_extract_hdfix_val8.out 2>&1
$PY -I src/stack_features.py --dirs data_proc/kata_val8 data_proc/kata_p3 --profiles 15k 8k 4k 2k 1d 3d 5d 7d --profiles2 6k 3k 1k --fix-dirs data_proc/kata_hdfix data_proc/kata_p3 --fix-profiles 15k 8k 4k 2k 1d 3d 5d 7d --fix-profiles2 6k 3k 1k --out data_proc/kata_val8pf.pkl > runs/stack_features_val8pf.out 2>&1
$PY -I src/stack_cv.py --name k8r3v_p3f --table data_proc/kata_games8p.pkl data_proc/kata_games3p.pkl data_proc/kata_val8pf.pkl --cnn data_proc/cnn_logits_v4_v11.npz data_proc/cnn_logits_v4_r3_v11.npz data_proc/cnn_logits_v4_val8_v11.npz --threads 6 > runs/cv_k8r3v_p3f.out 2>&1
echo CHAIN_VAL8FIX_DONE
