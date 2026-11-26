#!/bin/bash
# wait for pass 2 to finish, then run pass 3: 2 new games/player, main net + all 8 human profiles
cd "$(dirname "$0")/.."
while pgrep -f "kata_features.py --keys data_proc/kata_games.pkl" > /dev/null; do sleep 60; done
${PYTHON:-python} -I src/kata_features.py --games-per-player 2 --seed 1 --exclude-keys data_proc/kata_games.pkl \
  --profiles rank_15k rank_8k rank_4k rank_2k rank_1d rank_3d rank_5d rank_7d --out data_proc/kata3 > runs/kata_extract3.out 2>&1
