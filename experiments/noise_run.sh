#!/bin/bash
# Symmetry-noise experiment on 128 fake-test games: 2 random runs, fixed symmetry twice, and the other 7 symmetries. Finished runs are skipped on restart.
cd "$(dirname "$0")/.."; S=data_proc/exp/noise; PY=${PYTHON:-python}; export AICUP_PROC=$PWD/data_proc/v11
P="rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d"; FK=data_proc/fake_test/rank_prediction_test_public.csv; mkdir -p $S
run(){ [ -f $S/$1/.done ] && return; $PY -I src/kata_features.py --test $FK --limit 128 --cfg $2 --sym $3 --profiles $P --out $S/$1 2>/dev/null | tail -n 1; touch $S/$1/.done; }
run R1 analysis.cfg 0; run R2 analysis.cfg 0; run F0 an_fixed.cfg 0; run F0b an_fixed.cfg 0
for s in 1 2 3 4 5 6 7; do run F$s an_fixed.cfg $s; done
$PY -I experiments/noise_an.py $S
echo NOISE_DONE
