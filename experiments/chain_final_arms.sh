#!/bin/bash
# Final harness arms (2026-11-17; PLAN 18:03): arm I = info features (PAR=1 H1S=1) on the m12r channel (XTAG oid_m12rpq); arm M = multi-task set family
# (QLOSS=mt0 MT_DROP=0) on the m12r channel (GBM caches copied from the m12r arm, so only the set models are trained). Three single-colour evaluations each.
#   bash runs/chain_final_arms.sh > runs/chain_final_arms.out 2>&1      (run a COPY under runs/)
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}; O=data_proc/exp/qbig; date
for e in "D2 0 0" "D1 0 0" "D2 1 1"; do set -- $e; for n in gbm gbmN; do s=${n}_$1xoid_m12rk$3_q$2esR$1.npy; d=${n}_$1xoid_m12rmt0k$3_q$2esR$1.npy; [ -e $O/$d ] || cp $O/$s $O/$d; done; done
h() { tp=$1; seed=$2; K=$3; arm=$4; shift 4; env "$@" XCH=runs/cv_AB${tp}oidm12r${K} nice $PY -I experiments/qset_big.py $seed $K es $tp $tp > runs/final_${arm}_${tp}_s${seed}k${K}.out 2>&1; }
P=()
for e in "D2 0 0" "D1 0 0" "D2 1 1"; do set -- $e
  h $1 $2 $3 I PAR=1 H1S=1 XTAG=oid_m12rpq & P+=($!)
  h $1 $2 $3 M QLOSS=mt0 MT_DROP=0 XTAG=oid_m12r & P+=($!)
done
fail=0; for p in "${P[@]}"; do wait $p || fail=1; done; date; [ $fail = 0 ] || { echo "*** an evaluation failed ***"; grep -l Traceback runs/final_*_s*.out; exit 1; }; echo ARMS_DONE
$PY -I experiments/oid_cmp.py oid_m12rpq oid_m12r 2>&1 | grep "channel \"\|^==\|d1q form\|GBM \|set \|Error\|Traceback" | cut -c1-330
$PY -I experiments/diag_1117/mt0_cmp.py 2>&1 | cut -c1-330; date; echo ALL_DONE
