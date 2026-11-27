# R9 chain (2026-11-21; PLAN 01:39). Run as:  bash runs/chain_r9.sh > runs/chain_r9.out 2>&1   (a COPY under runs/ is executed)
# The identity network m2 with a FOURTH learning-rate cycle: m2Y (m2X weights + one more 40-epoch OneCycle cycle, experiments/midnet2.py MD_INIT=m2X) in place of m2W.
# R8 (three cycles, channel mXr) did not pass its rule against R7 (R5-form EQ score difference -0.0004), so the candidate in force is R7 (channel mWr): that is the
# reference arm here. Everything else as R7 / R8 (experiments/chain_r7.sh, chain_r8.sh).
# 1. wait for the R8 chain to end (CPU) and for the five folds of m2Y (runs/queue_wr_m2Y_13.out, _24.out; fold 0 from the pilot); 5-fold fusion t2 + t5 + NBact + m1L + m2Y, 4 board symmetries -> oid_t25nbm1L2Y.npz
# 2. red lines (automatic stop): pair memory (other-file same-fold share at >= 0.5 must not be more than 0.006 below t25nb's), increment transfer >= 0.67
# 3. harness arm oid_mYr against oid_mWr (R7) and oid_mXr (R8); the multi-task arm (QLOSS=mt0) on the same channel; R5-form comparisons
#    (experiments/diag_1118/r5form_cmp.py) against oid_mWr (THE DECISION: pooled EQ score difference > 0 and log-loss difference < 0), and for information against oid_mXr and oid_mLr
# 4. in parallel with the evaluations: the rebuild on that channel, prefix R -> submission_d1qr2.csv (d1q form, for the precheck against R7's) and submission_d1qr5.csv
#    (R5 form = the R9 candidate) + precheck
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; D=data_proc/exp/idnet; PY="${PYTHON:-python} -I"; FT=t25nbm1L2Y; CT=mYr; PFX=R; O=data_proc/exp/qbig
until grep -q "R8_BUILT\|R8 not built\|\*\*\*" runs/chain_r8.out 2>/dev/null; do sleep 120; done; sleep 90; date; echo "the R8 chain has ended"
for q in runs/queue_wr_m2Y_13.out runs/queue_wr_m2Y_24.out; do until grep -q "WR_DONE\|\*\*\*" $q 2>/dev/null; do sleep 120; done; grep -q WR_DONE $q || { echo "*** the network queue $q failed ***"; exit 1; }; done
for k in 0 1 2 3 4; do [ -f $D/m2Y_fold$k.pt ] && [ -f $D/m1L_fold$k.pt ] || { echo "*** weights of fold $k missing ***"; exit 1; }; done; date; echo "m1L, m2Y: all folds present"
[ -f $D/oid_$FT.npz ] || MID=m1L,m2Y MID_TTA=4 $PY experiments/idnet_nbfuse.py $FT t2:384:6,t5 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_$FT.out; grep "fusion (half\|unseen target" runs/idnet_nbfuse_$FT.out | cut -c1-330; tail -n 1 runs/idnet_nbfuse_$FT.out | cut -c1-600
[ -f $D/oid_$FT.npz ] || { echo "*** fusion failed ***"; exit 1; }; date; echo FUSION_DONE
OMP_NUM_THREADS=2 $PY experiments/diag_1115/pair_memory4.py $D/oid_t25nb.npz:t25nb $D/oid_t25nbm1L2X.npz:t25nbm1L2X $D/oid_$FT.npz:$FT > runs/pair_memory4_$FT.out 2>&1; cut -c1-420 runs/pair_memory4_$FT.out
OMP_NUM_THREADS=2 $PY experiments/diag_1116/oid_transfer_len.py $D/oid_t25nb.npz:nb $D/oid_t25nbm1L2X.npz:r8 $D/oid_$FT.npz:mL > runs/oid_transfer_len_$FT.out 2>&1; sed -n 1,11p runs/oid_transfer_len_$FT.out | cut -c1-420
FT=$FT $PY - <<'PYEOF' || { echo "*** RED LINE: stopping before the harness and the rebuild ***"; exit 1; }
import os, re, sys
FT = os.environ['FT']; t = open(f'runs/pair_memory4_{FT}.out').read(); sh = {}
for name, blk in re.findall(r'^(\S+):\n((?:   .*\n)+)', t, re.M): sh[name] = float(re.search(r'>= 0.5: other-file same-fold share ([0-9.]+)', blk).group(1))
u = open(f'runs/oid_transfer_len_{FT}.out').read(); inc = float(re.search(r'increment nb -> mL: train \S+ test \S+ increment ratio ([0-9.]+)', u).group(1))
print(f'red lines: pair memory share t25nb {sh["t25nb"]:.4f}, t25nbm1L2X {sh["t25nbm1L2X"]:.4f}, {FT} {sh[FT]:.4f} (stop if more than 0.006 below t25nb); increment transfer nb -> mL (> .5) {inc:.3f} (stop if < 0.67)')
sys.exit(0 if sh[FT] >= sh['t25nb'] - .006 and inc >= .67 else 1)
PYEOF
echo GATES_PASSED
# harness: the channel arm, then the multi-task arm on the same channel (GBM caches copied, only the set models are trained), then the comparison
(OID_OOF_SEEDS=3 OID_PROFILE_ROLE=1 bash experiments/chain_oid_h2.sh $D/oid_$FT.npz $CT oid_mWr oid_mXr > runs/chain_oid_h2_$CT.out 2>&1; grep -n "channel \"\|POOLED\|d1q form\|\*\*\*" runs/chain_oid_h2_$CT.out | cut -c1-330 | tail -n 24; date; echo H_ARM_DONE
 [ -f runs/oid_${CT}_harness.done ] || { echo "*** harness arm failed ***"; exit 1; }
 for e in "D2 0 0" "D1 0 0" "D2 1 1"; do set -- $e; for n in gbm gbmN; do s=${n}_$1xoid_${CT}k$3_q$2esR$1.npy; d=${n}_$1xoid_${CT}mt0k$3_q$2esR$1.npy; [ -e $O/$d ] || cp $O/$s $O/$d; done; done
 h() { QLOSS=mt0 MT_DROP=0 XTAG=oid_$CT XCH=runs/cv_AB$1oid$CT$3 nice $PY experiments/qset_big.py $2 $3 es $1 $1 > runs/r9_M_$1_s$2k$3.out 2>&1; }
 h D2 0 0 & p1=$!; h D1 0 0 & p2=$!; h D2 1 1 & p3=$!; fail=0; for p in $p1 $p2 $p3; do wait $p || fail=1; done; date; [ $fail = 0 ] || { echo "*** a multi-task evaluation failed ***"; grep -l Traceback runs/r9_M_*.out; exit 1; }
 $PY experiments/diag_1118/r5form_cmp.py oid_$CT oid_mWr > runs/r5form_cmp_$CT.out 2>&1; cut -c1-330 runs/r5form_cmp_$CT.out; for r in mXr mLr; do $PY experiments/diag_1118/r5form_cmp.py oid_$CT oid_$r > runs/r5form_cmp_${CT}_vs_$r.out 2>&1; sed -n 1,2p runs/r5form_cmp_${CT}_vs_$r.out | cut -c1-330; done; date; echo H_ALL_DONE) &
until grep -q "OID_H_CHANNEL_DONE\|\*\*\*" runs/chain_oid_h2_$CT.out 2>/dev/null; do sleep 20; done
grep -q OID_H_CHANNEL_DONE runs/chain_oid_h2_$CT.out || { echo "*** harness channel build failed ***"; wait; exit 1; }
export AICUP_GBM_BATCH=1 OID_PROFILE=1 OID_PROFILE_ROLE=1 OID_OOF_SEEDS=3
OMP_NUM_THREADS=6 $PY experiments/oid_stack.py $D/oid_$FT.npz $CT D2,D1 2,3,4 > runs/oid_stack_${CT}_prod.out 2>&1 && OMP_NUM_THREADS=6 $PY experiments/oid_stack.py $D/oid_$FT.npz $CT C3,C1,F 0,1,2,3,4 >> runs/oid_stack_${CT}_prod.out 2>&1 || { echo "*** production channel dirs failed ***"; tail -n 3 runs/oid_stack_${CT}_prod.out; wait; exit 1; }
tail -n 2 runs/oid_stack_${CT}_prod.out | cut -c1-200; unset OID_PROFILE OID_PROFILE_ROLE OID_OOF_SEEDS
bash experiments/chain_oid_sub.sh $CT $PFX submission_d1qr.csv > runs/chain_oid_sub_$PFX.out 2>&1; tail -n 3 runs/chain_oid_sub_$PFX.out | cut -c1-300
bash experiments/chain_oid_sub_d2.sh $CT $PFX > runs/chain_oid_sub_d2_$PFX.out 2>&1; tail -n 2 runs/chain_oid_sub_d2_$PFX.out | cut -c1-200
$PY experiments/make_blend_info.py submission_d1qr2.csv D2:1,D1:2,C3:1,C1:1,F:1 agg_gbm$PFX,agg_gbm${PFX}N qset$PFX,qset${PFX}N > runs/make_blend_d1qr2.out 2>&1; tail -n 3 runs/make_blend_d1qr2.out | cut -c1-300
$PY experiments/precheck_oid.py submission_d1qr2.csv agg_gbm$PFX,agg_gbm${PFX}N qset$PFX,qset${PFX}N $D/oid_$FT.npz D1,D1b,C3,C3b,C1,F,D2,D2b submission_d1qt2.csv > runs/precheck_d1qr2.out 2>&1; tail -n 12 runs/precheck_d1qr2.out | cut -c1-330
date; echo D1QR2_DONE
W3_CMP=submission_d1qt5.csv bash experiments/chain_mt_build.sh $CT $PFX submission_d1qr5.csv > runs/chain_mt_build_$PFX.out 2>&1; tail -n 6 runs/chain_mt_build_$PFX.out | cut -c1-300
wait; [ -f submission_d1qr5.csv ] && { md5sum submission_d1qr5.csv; date; echo R9_BUILT; } || echo "*** R9 not built ***"
