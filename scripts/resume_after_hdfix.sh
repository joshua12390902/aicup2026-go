#!/bin/bash
# resume the paused jobs once the handicap re-extraction (pid 32315) and the v1.1 logits are done
while kill -0 32315 2>/dev/null; do sleep 60; done
until grep -q LOGITS_DONE "$(dirname "$0")/../runs/cnn_logits_v11.out"; do sleep 30; done
for pg in $PG_E01 $PG_E02 $PG_VAL; do kill -CONT -- -\$pg; done
echo "RESUMED \$(date)"
