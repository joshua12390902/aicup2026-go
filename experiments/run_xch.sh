#!/bin/bash
# E20 (2026-11-11): question models with extra first-level evidence channels (experiments/run_channels.sh). Usage: run_xch.sh GROUP TAG MODE REF "chan chan ..."
# e.g. run_xch.sh C3 ph e C3 "open0 mid0 end0"  -> caches *_xph*; base families first, then mt0 (GBM caches copied).
cd "$(dirname "$0")/.."; P="${PYTHON:-python} -I"; G=$1; TAG=$2; MODE=$3; REF=$4; O=data_proc/exp/qbig
X=""; for c in $5; do X="$X,runs/cv_AB${G}$c"; done; export XCH=${X#,} XTAG=$TAG
TP=$([ $G = C3 ] && echo "" || echo $G); SUF=$MODE$([ $REF = C3 ] && echo "" || echo R$REF)
(date; nice $P experiments/qset_big.py 0 0 $MODE $G $REF; echo XCH_BASE_DONE
 cp --update=none $O/gbm_${TP}x${TAG}k0_q0$SUF.npy $O/gbm_${TP}x${TAG}mt0k0_q0$SUF.npy; cp --update=none $O/gbmN_${TP}x${TAG}k0_q0$SUF.npy $O/gbmN_${TP}x${TAG}mt0k0_q0$SUF.npy
 QLOSS=mt0 MT_DROP=0 nice $P experiments/qset_big.py 0 0 $MODE $G $REF; echo XCH_MT0_DONE; date) > runs/xch_${G}_${TAG}_$MODE.out 2>&1
