#!/bin/bash
# Pops lines "NAME train-args..." from notes/queue.txt (one at a time, flock-protected) and runs scripts/run_exp.sh on each.
# Start N workers for N concurrent GPU runs:  setsid nohup scripts/queue_worker.sh > runs/worker1.out 2>&1 &
cd "$(dirname "$0")/.."
Q=notes/queue.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export GPU_FRAC=${GPU_FRAC:-0.3}
while true; do
  LINE=$(flock $Q.lock bash -c "head -n1 $Q; sed -i '1d' $Q")
  [ -z "$LINE" ] && { echo "queue empty, worker exiting $(date)"; exit 0; }
  NAME=${LINE%% *}; ARGS=${LINE#* }
  echo "=== $(date +%m-%d_%H:%M) start $NAME: $ARGS"
  scripts/run_exp.sh $NAME $ARGS > runs/$NAME.out 2>&1
  echo "=== $(date +%m-%d_%H:%M) end $NAME: $(tail -1 runs/$NAME.out)"
done
