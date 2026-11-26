#!/bin/bash
# One CNN ablation run: train, then full validation (all 3,697 pseudo-queries, 48 moves/game), append a row to notes/cnn_ablation.tsv.
# Usage: setsid nohup scripts/run_exp.sh NAME [train.py args...] > runs/NAME.out 2>&1 &
set -u
cd "$(dirname "$0")/.."
NAME=$1; shift
PY=${PYTHON:-python}
$PY -I src/train.py --name "$NAME" "$@" || { echo "TRAIN FAILED $NAME"; exit 1; }
$PY -I src/eval_full.py --ckpt runs/$NAME/best.pt --cap 48 --nproc 12 --save runs/$NAME/val_probs.npz > runs/$NAME/eval_full.txt 2>&1
LINE=$(grep -m1 'score argmax' runs/$NAME/eval_full.txt)
BEST=$(grep -m1 'done. best val score' runs/$NAME/log.txt | awk '{print $NF}')
mkdir -p notes
printf '%s\t%s\tinner_best=%s\t%s\t%s\n' "$(date +%m-%d_%H:%M)" "$NAME" "$BEST" "$LINE" "$*" >> notes/cnn_ablation.tsv
echo "DONE $NAME: $LINE"
