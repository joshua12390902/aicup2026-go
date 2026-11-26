#!/bin/bash
# Clean one-side sequence channels: the token Transformer fed only the opponent's (or only the target's) moves, fixed-symmetry tokens, 5 folds;
# then as question-level channels next to the GBM opponent channel.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 GPU_FRAC=0.3; PY=${PYTHON:-python}; date
for sd in opp target; do grep -q '^done\.' runs/seqF_$sd/log.txt 2>/dev/null || $PY -I src/seq_train.py --name seqF_$sd --data data_proc/seq/F.npz --side-only $sd --epochs 20 2>&1 | grep -E 'fold [0-9] done|OOF over|Error' | cut -c1-170; done; date
$PY -I experiments/seq_as_arm.py seqF_opp seqF_target
for s in 0 1; do echo "== seed $s"; $PY -I experiments/twochan2.py $s runs/cv_ABo runs/cv_SEQ_seqF_opp runs/cv_SEQ_seqF_target 2>&1 | grep --line-buffered -v Warning; done; date; echo SEQSIDE_DONE
