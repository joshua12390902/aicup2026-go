#!/bin/bash
# Harness arm for an EXISTING identity feature file and an explicit channel tag (2026-11-16; chain_oid_h.sh derives both from a network tag and builds one arm).
# Several arms - channel options of experiments/oid_stack.py - can share one identity file; every arm is evaluated on the same questions (the three
# single-colour evaluations of chain_oid_h.sh: D2 seed 0, D1 seed 0, D2 seed 1), so two arms are compared pairwise with experiments/oid_cmp.py.
# The channel options are read from the environment and inherited by oid_stack.py: OID_PROFILE (default 1), OID_PROFILE_ROLE, OID_PROFILE_MGF, OID_OOF_SEEDS.
#   [OID_PROFILE_ROLE=1] [OID_OOF_SEEDS=3] bash experiments/chain_oid_h2.sh OIDFILE CHTAG REFX [REFX2]     -> channel tag CHTAG, XTAG oid_<CHTAG>
# REFX / REFX2: XTAGs of the reference arms (e.g. oid_t25nbp); their harness caches must exist when this arm finishes.
# Choose a CHTAG that ends with a letter (the channel dirs are runs/cv_AB<GROUP>oid<CHTAG><K>).
# Review 2026-11-16 (the first version copied two defects of chain_oid_h.sh): the script refuses to start if ANY harness cache, channel dir or channel cache
# of the tag exists (the harness caches are keyed by the XTAG only; qset_big.py reloads them silently); the channel build is judged by the exit status of
# oid_stack.py, not by the existence of a file; each evaluation's exit status is checked and runs/<XTAG>_harness.done is written only if all three succeeded;
# errors of oid_cmp.py are shown. HWAIT=<file>.done: wait for that file (or <file>.failed) before the three evaluations start (to queue an arm behind another one).
F=$1; CT=$2; REFX=$3; REFX2=$4; [ -n "$F" ] && [ -n "$CT" ] && [ -n "$REFX" ] || { echo "usage: chain_oid_h2.sh OIDFILE CHTAG REFX [REFX2]"; exit 1; }
XT=oid_$CT; cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 OID_PROFILE=${OID_PROFILE:-1}; PY=${PYTHON:-python}; D=data_proc/exp/idnet; date
echo "arm $CT: identity file $F, OID_PROFILE=$OID_PROFILE OID_PROFILE_ROLE=${OID_PROFILE_ROLE:-0} OID_PROFILE_MGF=${OID_PROFILE_MGF:-default} OID_OOF_SEEDS=${OID_OOF_SEEDS:-1}"
if compgen -G "data_proc/exp/qbig/*x${XT}k*" > /dev/null || compgen -G "runs/cv_AB*oid${CT}[0-9]" > /dev/null || [ -e $D/oidstack_$CT.npz ] || [ -e runs/${XT}_harness.done ]; then echo "*** harness caches, channel dirs or a channel cache of $XT / $CT already exist: choose another CHTAG ***"; exit 1; fi
[ -f "$F" ] || { echo "*** $F missing ***"; exit 1; }
OMP_NUM_THREADS=6 $PY -I experiments/oid_stack.py $F $CT D2,D1 0,1 > runs/oid_stack_h_$CT.out 2>&1; rc=$?
grep -v Warning runs/oid_stack_h_$CT.out | grep "alone\|test games\|rank profiles\|role-matched\|Error\|HD[01] [BW]" | cut -c1-330
[ $rc = 0 ] && [ -f runs/cv_ABD1oid${CT}1/oof.npz ] || { echo "*** channel build failed (exit status $rc; runs/oid_stack_h_$CT.out) ***"; exit 1; }; date; echo OID_H_CHANNEL_DONE
[ -n "$HWAIT" ] && { until [ -f "$HWAIT" ] || [ -f "${HWAIT%.done}.failed" ]; do sleep 30; done; date; echo "$HWAIT (or its .failed twin) present: starting the evaluations"; }
h() { XCH=$1 XTAG=$XT nice $PY -I experiments/qset_big.py $2 $3 es $4 $4 > runs/${XT}_$4_es_s$2k$3.out 2>&1; }
h runs/cv_ABD2oid${CT}0 0 0 D2 & p1=$!; h runs/cv_ABD1oid${CT}0 0 0 D1 & p2=$!; h runs/cv_ABD2oid${CT}1 1 1 D2 & p3=$!; fail=0; for p in $p1 $p2 $p3; do wait $p || fail=1; done; date
[ $fail = 0 ] || { echo "*** an evaluation failed: see runs/${XT}_*_es_s*.out ***"; grep -l "Traceback" runs/${XT}_*_es_s*.out; touch runs/${XT}_harness.failed; exit 1; }
echo OID_H_HARNESS_DONE; touch runs/${XT}_harness.done
for c in "$XT $REFX" ${REFX2:+"$XT $REFX2"} "$XT -"; do $PY -I experiments/oid_cmp.py $c 2>&1 | grep "channel \"\|^==\|d1q form\|GBM \|set \|Error\|Traceback" | cut -c1-330; done
$PY -I experiments/diag_1116/oid_cmp_hd.py $XT $REFX 2>&1 | grep -v Warning | cut -c1-330; date; echo OID_H_ALL_DONE
