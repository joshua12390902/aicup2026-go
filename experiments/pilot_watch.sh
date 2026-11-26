#!/bin/bash
# fold-0 evaluation of the two diversity pilots (m1b, m3) as soon as the afternoon chain reports them: fusion with MID_TTA=4, pair memory (single fold), yardstick.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; D=data_proc/exp/idnet; PY="${PYTHON:-python} -I"; REF=$D/oid_t25nbm12t4_f0.npz
fuse() { tag=$1; mid=$2; [ -f $D/oid_${tag}_f0.npz ] && { echo "$tag exists"; return 0; }
  for try in 1 2 3; do MID=$mid MID_TTA=4 $PY experiments/idnet_nbfuse.py $tag t2:384:6,t5 1.25 0 2>&1 | grep -v "Warning\|s.enc" > runs/idnet_nbfuse_${tag}_f0.out; [ -f $D/oid_${tag}_f0.npz ] && break; echo "fusion $tag: attempt $try failed ($(tail -n 1 runs/idnet_nbfuse_${tag}_f0.out | cut -c1-160))"; sleep 120; done
  [ -f $D/oid_${tag}_f0.npz ] && tail -n 2 runs/idnet_nbfuse_${tag}_f0.out | cut -c1-500; }
until grep -q "M1B_F0_DONE\|RED LINE\|fusion failed" runs/chain_h2_r3.out 2>/dev/null; do sleep 60; done
grep -q M1B_F0_DONE runs/chain_h2_r3.out || { echo "chain stopped before the pilots"; exit 1; }
date; fuse t25nbm12bt4 m1,m2,m1b && { OMP_NUM_THREADS=2 $PY experiments/diag_1115/pair_memory5.py $D/oid_t25nb.npz $D/oid_t25nbm12bt4_f0.npz:m12b $REF:m12 0 > runs/pair_memory5_m12b.out 2>&1; tail -n 6 runs/pair_memory5_m12b.out | cut -c1-330
  THREADS=3 $PY experiments/diag_1115/chan_value_cond3.py $REF:m12 $D/oid_t25nbm12bt4_f0.npz:m12b > runs/chan_value_cond3_f0_m12b.out 2>&1; grep -v Warning runs/chan_value_cond3_f0_m12b.out | cut -c1-330; }; date; echo PILOT_M1B_EVAL_DONE
until grep -q "M3_F0_DONE" runs/chain_h2_r3.out 2>/dev/null; do sleep 60; done
date; fuse t25nbm123t4 m1,m2,m3; fuse t25nbm12b3t4 m1,m2,m1b,m3
F=""; for t in t25nbm12bt4:m12b t25nbm123t4:m123 t25nbm12b3t4:m12b3; do [ -f $D/oid_${t%%:*}_f0.npz ] && F="$F $D/oid_${t%%:*}_f0.npz:${t##*:}"; done
[ -f $D/oid_t25nbm123t4_f0.npz ] && { OMP_NUM_THREADS=2 $PY experiments/diag_1115/pair_memory5.py $D/oid_t25nb.npz $D/oid_t25nbm123t4_f0.npz:m123 $REF:m12 0 > runs/pair_memory5_m123.out 2>&1; tail -n 6 runs/pair_memory5_m123.out | cut -c1-330; }
THREADS=3 $PY experiments/diag_1115/chan_value_cond3.py $REF:m12 $F > runs/chan_value_cond3_f0_m123.out 2>&1; grep -v Warning runs/chan_value_cond3_f0_m123.out | cut -c1-330; date; echo PILOT_M3_EVAL_DONE
