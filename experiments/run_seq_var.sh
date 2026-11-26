#!/bin/bash
# Fold-0 variants of the move-sequence Transformer (model-level screening before the stacker comparison): one "name|args" per line on stdin.
#   printf 'seqv_big|--d 256 --layers 6 --ff 1024 --heads 8\n' | bash experiments/run_seq_var.sh [data npz]
D=${1:-data_proc/seq/AB.npz}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 GPU_FRAC=0.2; PY=${PYTHON:-python}
while IFS='|' read -r name args; do
  [ -z "$name" ] && continue
  grep -q '^done\.' runs/$name/log.txt 2>/dev/null || $PY -I src/seq_train.py --name $name --data $D --only-fold 0 $args > runs/$name.out 2>&1
  echo "$name [$args]: $(grep 'fold 0 done' runs/$name/log.txt | tail -n 1 | cut -c13-170)"
done; echo SEQVAR_DONE
