#!/bin/bash
# E24 / E25 (2026-11-11): question models with extra label-free per-game information (switches of experiments/qset_big.py).
# Usage: run_qinfo.sh XTAG GROUP MODE REF [SEED K]     XTAG: par (PAR=1: who played the last move) | h1 (H1S=1: direction of handicap-1 games) | pq (both)
# e.g. run_qinfo.sh pq C3 e C3 -> caches *_x<XTAG>* (the tag "ph" is taken by E20); base families first, then mt0 (GBM caches copied). Compare: experiments/xch_cmp.py '' k0_q0e par h1 pq
cd "$(dirname "$0")/.."; P="${PYTHON:-python} -I"; export XTAG=$1; G=$2; MODE=$3; REF=$4; SEED=${5:-0}; K=${6:-0}; O=data_proc/exp/qbig
case $XTAG in par) export PAR=1;; h1) export H1S=1;; pq) export PAR=1 H1S=1;; *) echo "unknown XTAG $XTAG"; exit 1;; esac
TP=$([ $G = C3 ] && echo "" || echo $G); SUF=$MODE$([ $REF = C3 ] && echo "" || echo R$REF)
(date; nice $P experiments/qset_big.py $SEED $K $MODE $G $REF; echo QINFO_BASE_DONE
 cp --update=none $O/gbm_${TP}x${XTAG}k${K}_q$SEED$SUF.npy $O/gbm_${TP}x${XTAG}mt0k${K}_q$SEED$SUF.npy; cp --update=none $O/gbmN_${TP}x${XTAG}k${K}_q$SEED$SUF.npy $O/gbmN_${TP}x${XTAG}mt0k${K}_q$SEED$SUF.npy
 QLOSS=mt0 MT_DROP=0 nice $P experiments/qset_big.py $SEED $K $MODE $G $REF; echo QINFO_MT0_DONE; date) > runs/qinfo_${XTAG}_${G}_${MODE}_s${SEED}k$K.out 2>&1
