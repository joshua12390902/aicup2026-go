#!/bin/bash
# E24 (2026-11-11): question models with the parity winner (PAR=1 of experiments/qset_big.py). Usage: run_par.sh GROUP MODE REF [SEED K]
# e.g. run_par.sh C3 e C3  -> caches *_xpar*; base families first, then mt0 (GBM caches copied). Compare: experiments/xch_cmp.py '' k0_q0e par
cd "$(dirname "$0")/.."; P="${PYTHON:-python} -I"; G=$1; MODE=$2; REF=$3; SEED=${4:-0}; K=${5:-0}; O=data_proc/exp/qbig; export PAR=1 XTAG=par
TP=$([ $G = C3 ] && echo "" || echo $G); SUF=$MODE$([ $REF = C3 ] && echo "" || echo R$REF)
(date; nice $P experiments/qset_big.py $SEED $K $MODE $G $REF; echo PAR_BASE_DONE
 cp --update=none $O/gbm_${TP}xpark${K}_q$SEED$SUF.npy $O/gbm_${TP}xparmt0k${K}_q$SEED$SUF.npy; cp --update=none $O/gbmN_${TP}xpark${K}_q$SEED$SUF.npy $O/gbmN_${TP}xparmt0k${K}_q$SEED$SUF.npy
 QLOSS=mt0 MT_DROP=0 nice $P experiments/qset_big.py $SEED $K $MODE $G $REF; echo PAR_MT0_DONE; date) > runs/par_${G}_${MODE}_s${SEED}k$K.out 2>&1
