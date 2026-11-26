#!/bin/bash
# What the capped-logit stackers score when questions carry all-move logits (the test-day condition), paired against consistent arms.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
C="data_proc/cnn_logits_v5all_A.npz data_proc/cnn_logits_v5all_B_val.npz data_proc/cnn_logits_v5all_B_tr.npz"; A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"
for d in cv_AB_v5 cv_ABr1_v5 cv_ABr2_v5 cv_ABr3_v5 cv_ABr4_v5; do [ -f runs/$d/oof_v5all.npz ] || $PY -I experiments/oof_alt.py runs/$d --table $A --cnn $C 2>&1 | grep -v Warning; done
for d in cv_ABf_v5 cv_ABfr1_v5 cv_ABfr2_v5 cv_ABfr3_v5 cv_ABfr4_v5; do [ -f runs/$d/oof_v5all.npz ] || $PY -I experiments/oof_alt.py runs/$d --table data_proc/kata_gamesF.pkl --cnn $C 2>&1 | grep -v Warning; done
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/blend_cv.py $s --arms mismatch 2>&1 | grep -E 'seed|^(base|fixed|a0\+|fa0\+|baseM|fixedM)|M\+|single game| - ' | grep -vE '^(base1|r[234]|f[1-4]|a[1-4]|fa[1-4]|base1M|r[234]M|f[1-4]M) '; done
date; echo MISMATCH_DONE
