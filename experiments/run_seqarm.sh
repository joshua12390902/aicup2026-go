#!/bin/bash
# The sequence Transformer runs named in $1 (comma separated) as pipelines of their own, blended with the stackers at the question level.
N=${1:-seq1}; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 SEQ_ARMS=$N; PY=${PYTHON:-python}
for n in ${N//,/ }; do until grep -q '^done\.' runs/$n/log.txt 2>/dev/null; do sleep 30; done; done; date
$PY -I experiments/seq_as_arm.py ${N//,/ }
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/blend_cv.py $s --arms seqarm 2>&1 | grep -v -E 'Warning|var = ' | grep -v -E '^(a|s)[0-4] '; done
date; echo SEQARM_DONE
