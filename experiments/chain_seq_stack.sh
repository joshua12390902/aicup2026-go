#!/bin/bash
# Move-sequence Transformer inside the pipeline: out-of-fold seq features appended to the tables, 5 random-symmetry stackers on them
# (cv_ABs{0..4}_<name>), paired comparison with the v5 all-moves stackers (blend_cv.py --arms seq).   bash experiments/chain_seq_stack.sh [seq1]
N=${1:-seq1}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 SEQ_NAME=$N; PY=${PYTHON:-python}
until grep -q '^done\.' runs/$N/log.txt 2>/dev/null; do sleep 30; done; date; grep -E 'fold [0-9] done|OOF over' runs/$N/log.txt | cut -c1-170
$PY -I experiments/add_seq_table.py runs/$N/oof.npz data_proc/kata_gamesA.pkl data_proc/kata_gamesA_$N.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_val_$N.pkl data_proc/kata_gamesB_tr.pkl data_proc/kata_gamesB_tr_$N.pkl
C="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz"; A="data_proc/kata_gamesA_$N.pkl data_proc/kata_gamesB_val_$N.pkl data_proc/kata_gamesB_tr_$N.pkl"
for k in 0 1 2 3 4; do [ -f runs/cv_ABs${k}_$N/meta.json ] || $PY -I src/stack_cv.py --name ABs${k}_$N --table $A --cnn $C --threads 6 --seed-start $k 2>&1 | grep -E 'games,|OOF single|Error' | cut -c1-150; done; date
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/blend_cv.py $s --arms seq 2>&1 | grep -v -E 'Warning|var = '; done
date; echo SEQSTACK_DONE
