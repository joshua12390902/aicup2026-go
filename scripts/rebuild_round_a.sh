#!/bin/bash
# Rebuild after the 11/02 data loss, round A: KataGo features for 4 games per player (all 8,007 players), one pass with the
# main net + all 11 humanSL profiles, handicap-aware (v1.1 parse). Then the per-game table. Runs alongside CNN training.
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export AICUP_PROC=$PWD/data_proc/v11
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"
date; $PY -I src/kata_features.py --games-per-player 4 --seed 0 --profiles $P --out data_proc/kataA --skip-done 2>&1 | tail -20; date
$PY -I src/stack_features.py --dirs data_proc/kataA --profiles 15k 8k 6k 4k 3k 2k 1k 1d 3d 5d 7d --profiles2 --out data_proc/kata_gamesA.pkl 2>&1 | tail -3
echo ROUND_A_DONE
