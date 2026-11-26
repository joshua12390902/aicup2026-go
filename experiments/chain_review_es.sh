#!/bin/bash
# Follow-up of the 2026-11-08 harness review (research/reviews/2026-11-08_harness.md, findings 1-2):
#  (1) test-like evaluation: ONE colour per question (as every test question) drawn from the D2 games (40 per player, so 15/20-game
#      single-colour questions exist) -> qset_big mode "es" with REF D2 on the D2 pipeline, production set models and the mt0 set models;
#  (2) production-like averaging: pipelines K = 1..4 of C3 in mode "e" (same evaluation questions as K = 0), so that the 5-pipeline mean of
#      each family can be compared with the single-pipeline caches every decision so far was based on.
#   bash experiments/chain_review_es.sh        output runs/review_es.out
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; date
nice -n 5 $PY -I experiments/qset_big.py 0 0 es D2 D2 2>&1 | grep -v 'fold [0-9]:' | cut -c1-420; date; echo ES_BASE_DONE
QLOSS=mt0 MT_DROP=0 nice -n 5 $PY -I experiments/qset_big.py 0 0 es D2 D2 2>&1 | grep -v 'fold [0-9]:' | cut -c1-420; date; echo ES_MT0_DONE
for K in 1 2 3 4; do nice -n 5 $PY -I experiments/qset_big.py 0 $K e C3 2>&1 | grep -v 'fold [0-9]:' | cut -c1-420; date; echo K${K}_DONE; done
echo REVIEW_DONE
