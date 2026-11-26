#!/bin/bash
# 2026-11-20 18:5x: repair of the R7 harness arm. The D1 s0k0 evaluation of oid_mWr died with a CUDA out-of-memory error at 18:19 (the GPU was full because of a
# duplicated m2X training; PLAN 18:36), so chain_oid_h2.sh stopped and the R7 chain skipped the multi-task arm and the comparison. This script redoes exactly the
# skipped steps with the commands of experiments/chain_oid_h2.sh and experiments/chain_r7.sh (the GBM caches of D1 were written before the failure and are reloaded;
# the two D2 evaluations finished and are not rerun). Do not edit while it runs.
cd "$(dirname "$0")"; until [ -f src/common.py ] || [ "$PWD" = / ]; do cd ..; done; export AICUP_PROC=$PWD/data_proc/v11 OID_PROFILE=1; PY="${PYTHON:-python} -I"; CT=mWr; XT=oid_$CT; O=data_proc/exp/qbig; date
[ -f runs/${XT}_D1_es_s0k0.oom.out ] || mv runs/${XT}_D1_es_s0k0.out runs/${XT}_D1_es_s0k0.oom.out
XCH=runs/cv_ABD1oid${CT}0 XTAG=$XT nice $PY experiments/qset_big.py 0 0 es D1 D1 > runs/${XT}_D1_es_s0k0.out 2>&1 || { echo "*** the D1 evaluation failed again ***"; tail -n 3 runs/${XT}_D1_es_s0k0.out; echo R7H_REPAIR_FAILED; exit 1; }
for s in D2_es_s0k0 D1_es_s0k0 D2_es_s1k1; do grep -q "GBM both x 0.50 + set both x 0.50" runs/${XT}_$s.out || { echo "*** evaluation $s incomplete ***"; echo R7H_REPAIR_FAILED; exit 1; }; done
date; echo OID_H_HARNESS_DONE; rm -f runs/${XT}_harness.failed; touch runs/${XT}_harness.done
for c in "$XT oid_mLr" "$XT -"; do $PY experiments/oid_cmp.py $c 2>&1 | grep "channel \"\|^==\|d1q form\|GBM \|set \|Error\|Traceback" | cut -c1-330; done
$PY experiments/diag_1116/oid_cmp_hd.py $XT oid_mLr 2>&1 | grep -v Warning | cut -c1-330; date; echo H_ARM_DONE
for e in "D2 0 0" "D1 0 0" "D2 1 1"; do set -- $e; for n in gbm gbmN; do s=${n}_$1xoid_${CT}k$3_q$2esR$1.npy; d=${n}_$1xoid_${CT}mt0k$3_q$2esR$1.npy; [ -e $O/$d ] || cp $O/$s $O/$d; done; done
h() { QLOSS=mt0 MT_DROP=0 XTAG=oid_$CT XCH=runs/cv_AB$1oid$CT$3 nice $PY experiments/qset_big.py $2 $3 es $1 $1 > runs/r7_M_$1_s$2k$3.out 2>&1; }
h D2 0 0 & p1=$!; h D1 0 0 & p2=$!; h D2 1 1 & p3=$!; fail=0; for p in $p1 $p2 $p3; do wait $p || fail=1; done; date; [ $fail = 0 ] || { echo "*** a multi-task evaluation failed ***"; grep -l Traceback runs/r7_M_*.out; echo R7H_REPAIR_FAILED; exit 1; }
$PY experiments/diag_1118/r5form_cmp.py oid_$CT oid_mLr > runs/r5form_cmp_$CT.out 2>&1; cut -c1-330 runs/r5form_cmp_$CT.out; date; echo H_ALL_DONE; echo R7H_REPAIR_DONE
