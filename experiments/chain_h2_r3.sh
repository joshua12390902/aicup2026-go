# H2 + R3 chain (2026-11-16). Run as:  bash <this file> > runs/chain_h2_r3.out 2>&1   (a COPY under runs/ is executed, so this draft can still be edited)
# 1. wait for the last m2 fold; 5-fold fusion t25 + NBact + m1 + m2 with 4 board symmetries -> oid_t25nbm12.npz
# 2. red lines (automatic stop): pair memory (other-file same-fold share at >= 0.5 must not be more than 0.006 below t25nb's), increment transfer >= 0.67
# 3. harness arm B1 (role-matched profiles, 3 out-of-fold seeds; channel tag m12r) and, in parallel with its three evaluations, the rebuild R3 on that channel
#    (prefix U; question models of every group incl. D2; blend D2:1,D1:2,C3:1,C1:1,F:1) -> submission_d1qu2.csv + precheck
# 4. harness arm B0 (standard profiles with the per-fold generic matrix, 3 seeds; tag m12p) queued behind B1's evaluations; final paired comparisons
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; D=data_proc/exp/idnet; PY="${PYTHON:-python} -I"
until [ -f $D/m2_fold4.pt ] && grep -q "^done" runs/midnet2_m2_f4.out 2>/dev/null; do sleep 30; done; date; echo "m2: all folds present"
MID=m1,m2 MID_TTA=4 $PY experiments/idnet_nbfuse.py t25nbm12 t2:384:6,t5 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_t25nbm12.out; tail -n 1 runs/idnet_nbfuse_t25nbm12.out | cut -c1-600
[ -f $D/oid_t25nbm12.npz ] || { echo "*** fusion failed ***"; exit 1; }; date; echo FUSION_DONE
OMP_NUM_THREADS=2 $PY experiments/diag_1115/pair_memory4.py $D/oid_t25nb.npz:t25nb $D/oid_t25nbm.npz:t25nbm $D/oid_t25nbm12.npz:t25nbm12 > runs/pair_memory4_t25nbm12.out 2>&1; cut -c1-420 runs/pair_memory4_t25nbm12.out
$PY experiments/diag_1115/transfer_ratio.py $D/oid_t25nb.npz:t25nb $D/oid_t25nbm.npz:t25nbm $D/oid_t25nbm12.npz:t25nbm12 > runs/transfer_ratio_t25nbm12.out 2>&1; cut -c1-300 runs/transfer_ratio_t25nbm12.out
OMP_NUM_THREADS=2 $PY experiments/diag_1116/oid_transfer_len.py $D/oid_t25nb.npz:nb $D/oid_t25nbm.npz:m1 $D/oid_t25nbm12.npz:m12 > runs/oid_transfer_len_t25nbm12.out 2>&1; sed -n 1,11p runs/oid_transfer_len_t25nbm12.out | cut -c1-420
$PY - <<'PYEOF' || { echo "*** RED LINE: stopping before the harness and the rebuild ***"; exit 1; }
import re, sys
t = open('runs/pair_memory4_t25nbm12.out').read(); sh = {}
for name, blk in re.findall(r'^(\S+):\n((?:   .*\n)+)', t, re.M): sh[name] = float(re.search(r'>= 0.5: other-file same-fold share ([0-9.]+)', blk).group(1))
u = open('runs/oid_transfer_len_t25nbm12.out').read(); inc = float(re.search(r'increment nb -> m12: train \S+ test \S+ increment ratio ([0-9.]+)', u).group(1))
print(f'red lines: pair memory share t25nb {sh["t25nb"]:.4f}, t25nbm {sh["t25nbm"]:.4f}, t25nbm12 {sh["t25nbm12"]:.4f} (stop if more than 0.006 below t25nb); increment transfer nb -> m12 (> .5) {inc:.3f} (stop if < 0.67)')
sys.exit(0 if sh['t25nbm12'] >= sh['t25nb'] - .006 and inc >= .67 else 1)
PYEOF
echo GATES_PASSED
# fold-0 pilots of two diversity partners, one after the other (each well under 4 GPU-h): m1b = a second m1-class network (seed 1, 13x13 window; about 1 h),
# then m3 = a second m2-class network (seed 1, 13x13 window; the design panel's choice; about 2-3 h)
(MD_SEED=1 MD_WIN=13 $PY experiments/midnet.py m1b 20 0 > runs/midnet_m1b_f0.out 2>&1; grep "held-out" runs/midnet_m1b_f0.out | tail -n 1 | cut -c1-200; date; echo M1B_F0_DONE
 MD_SEED=1 MD_WIN=13 MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96 $PY experiments/midnet2.py m3 20 0 > runs/midnet2_m3_f0.out 2>&1; grep "held-out" runs/midnet2_m3_f0.out | tail -n 1 | cut -c1-200; date; echo M3_F0_DONE) &
(OID_OOF_SEEDS=3 OID_PROFILE_ROLE=1 bash experiments/chain_oid_h2.sh $D/oid_t25nbm12.npz m12r oid_t25nbmp > runs/chain_oid_h2_m12r.out 2>&1; grep -n "channel \"\|POOLED\|d1q form\|\*\*\*" runs/chain_oid_h2_m12r.out | cut -c1-330 | tail -n 24; date; echo H2_B1_DONE) &
(OID_OOF_SEEDS=3 OID_PROFILE_MGF=1 HWAIT=runs/oid_m12r_harness.done bash experiments/chain_oid_h2.sh $D/oid_t25nbm12.npz m12p oid_t25nbmp > runs/chain_oid_h2_m12p.out 2>&1; grep -n "channel \"\|POOLED\|d1q form\|\*\*\*" runs/chain_oid_h2_m12p.out | cut -c1-330 | tail -n 24
 for t in "oid_m12r oid_m12p"; do $PY experiments/oid_cmp.py $t 2>&1 | grep "channel \"\|^==\|d1q form\|Error" | cut -c1-330; $PY experiments/diag_1116/oid_cmp_hd.py $t 2>&1 | grep -v Warning | cut -c1-330; done; date; echo H2_B0_DONE) &
until grep -q "OID_H_CHANNEL_DONE\|\*\*\*" runs/chain_oid_h2_m12r.out 2>/dev/null; do sleep 20; done
grep -q OID_H_CHANNEL_DONE runs/chain_oid_h2_m12r.out || { echo "*** harness channel build failed ***"; wait; exit 1; }
export AICUP_GBM_BATCH=1 OID_PROFILE=1 OID_PROFILE_ROLE=1 OID_OOF_SEEDS=3
OMP_NUM_THREADS=6 $PY experiments/oid_stack.py $D/oid_t25nbm12.npz m12r D2,D1 2,3,4 > runs/oid_stack_m12r_prod.out 2>&1 && OMP_NUM_THREADS=6 $PY experiments/oid_stack.py $D/oid_t25nbm12.npz m12r C3,C1,F 0,1,2,3,4 >> runs/oid_stack_m12r_prod.out 2>&1 || { echo "*** production channel dirs failed ***"; tail -n 3 runs/oid_stack_m12r_prod.out; wait; exit 1; }
tail -n 2 runs/oid_stack_m12r_prod.out | cut -c1-200; unset OID_PROFILE OID_PROFILE_ROLE OID_OOF_SEEDS
bash experiments/chain_oid_sub.sh m12r U submission_d1qu.csv > runs/chain_oid_sub_U.out 2>&1; tail -n 3 runs/chain_oid_sub_U.out | cut -c1-300
bash experiments/chain_oid_sub_d2.sh m12r U > runs/chain_oid_sub_d2_U.out 2>&1; tail -n 2 runs/chain_oid_sub_d2_U.out | cut -c1-200
$PY experiments/make_blend_info.py submission_d1qu2.csv D2:1,D1:2,C3:1,C1:1,F:1 agg_gbmU,agg_gbmUN qsetU,qsetUN > runs/make_blend_d1qu2.out 2>&1; tail -n 3 runs/make_blend_d1qu2.out | cut -c1-300
$PY experiments/precheck_oid.py submission_d1qu2.csv agg_gbmU,agg_gbmUN qsetU,qsetUN $D/oid_t25nbm12.npz D1,D1b,C3,C3b,C1,F,D2,D2b submission_d1qz.csv > runs/precheck_d1qu2.out 2>&1; tail -n 12 runs/precheck_d1qu2.out | cut -c1-330
wait; date; echo R3_DONE
