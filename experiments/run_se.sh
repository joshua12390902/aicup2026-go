#!/bin/bash
# SE network features: per-game tables + stacker retrain + paired comparison with the current stacker.
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11; PY=${PYTHON:-python}
$PY -I - <<'PYEOF'
import sys; sys.path.insert(0, 'src')
import pandas as pd, numpy as np
from se_features import load_shards, add_se
S = load_shards('data_proc/se_infty'); print(len(S), 'games with SE output')
for n in ('A', 'B_val', 'B_tr'):
    d = add_se(pd.read_pickle(f'data_proc/kata_games{n}.pkl'), S); d.to_pickle(f'data_proc/kata_games{n}s.pkl'); c = [x for x in d.columns if x.startswith('se_')]; print(n, d.shape, len(c), 'se columns, missing', round(float(d[c[0]].isna().mean()), 4))
    if n == 'A': print({x: round(float(np.corrcoef(np.nan_to_num(d[x].values.astype(float)), d.label.values)[0, 1]), 3) for x in ('se_t_mean', 'se_o_mean', 'se_t_q50', 'se_t_q90', 'se_t_mid', 'se_t_end', 'se_t_lp', 'se_d_mean', 't_postmean_exp_rank')})
    if n == 'A': print(d.groupby('label')[['se_t_mean', 'se_t_std', 'se_o_mean']].mean().round(3).to_string())
PYEOF
T="data_proc/kata_gamesAs.pkl data_proc/kata_gamesB_vals.pkl data_proc/kata_gamesB_trs.pkl"; C="data_proc/cnn_logits_v5_A.npz data_proc/cnn_logits_v5_B_val.npz data_proc/cnn_logits_v5_B_tr.npz"
[ -f runs/cv_ABs_v5/meta.json ] || $PY -I src/stack_cv.py --name ABs_v5 --table $T --cnn $C --threads 6 2>&1 | tail -n 16
for s in 0 1; do echo "== question seed $s"; $PY -I experiments/pair_cv.py $s base=runs/cv_AB_v5 base_seq=runs/cv_AB_v5+se s=runs/cv_ABs_v5 s_seq=runs/cv_ABs_v5+se 2>&1 | grep -v -E 'Warning|var = '; done; echo SE_EVAL_DONE
