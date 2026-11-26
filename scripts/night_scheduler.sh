#!/bin/bash
# Resume the paused CNN runs one at a time as the active ones finish, then restart two queue workers.
cd "$(dirname "$0")/.."
B0=8514; E17=26562; E01=8617; E02=8725
( while kill -0 $B0 2>/dev/null; do sleep 60; done; kill -CONT -- -8609; echo "$(date +%m-%d_%H:%M) b0 finished -> resumed e01" ) &
( while kill -0 $E17 2>/dev/null; do sleep 60; done; kill -CONT -- -8718; echo "$(date +%m-%d_%H:%M) e17 finished -> resumed e02" ) &
wait
while kill -0 $E01 2>/dev/null || kill -0 $E02 2>/dev/null; do sleep 60; done
echo "$(date +%m-%d_%H:%M) e01/e02 finished -> starting 2 queue workers"
for i in 1 2; do setsid nohup scripts/queue_worker.sh > runs/worker_n$i.out 2>&1 & sleep 2; done
echo NIGHT_SCHEDULER_DONE
