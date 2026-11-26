#!/bin/bash
# Rebuild round B (after round A): bring the KataGo features back to the pre-wipe scale, single pass main net + 11 profiles each.
#   B_val: validation players +10 games (-> 14 per val player, test-sized questions for the second-level LR / agg_compare)
#   B_tr : every player +2 games (what kata3 was)
# Writes logs/round_b.log markers ROUND_B_VAL_DONE / ROUND_B_DONE.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export AICUP_PROC=$PWD/data_proc/v11
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"
P2="15k 8k 6k 4k 3k 2k 1k 1d 3d 5d 7d"
until grep -q ROUND_A_DONE logs/round_a.log; do sleep 120; done
date
$PY -I src/kata_features.py --only-val --games-per-player 10 --seed 1 --exclude-keys data_proc/kata_gamesA.pkl --profiles $P --out data_proc/kataB_val --skip-done > runs/kata_B_val.out 2>&1
$PY -I src/stack_features.py --dirs data_proc/kataB_val --profiles $P2 --profiles2 --out data_proc/kata_gamesB_val.pkl 2>&1 | tail -3
date; echo ROUND_B_VAL_DONE
$PY -I src/kata_features.py --games-per-player 2 --seed 2 --exclude-keys data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl --profiles $P --out data_proc/kataB_tr --skip-done > runs/kata_B_tr.out 2>&1
$PY -I src/stack_features.py --dirs data_proc/kataB_tr --profiles $P2 --profiles2 --out data_proc/kata_gamesB_tr.pkl 2>&1 | tail -3
date; echo ROUND_B_DONE
