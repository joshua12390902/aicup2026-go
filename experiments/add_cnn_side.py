"""Append per-side CNN logits (src/cnn_game_logits.py --by-side: logits_t over the target's moves, logits_o over the opponent's) to a
per-game table as cnnt_0..9, cnnt_exp and cnno_0..9, cnno_exp (centred like stack.add_cnn), for the one-side evidence channels.
  python experiments/add_cnn_side.py NPZ [NPZ ...] -- TABLE_IN TABLE_OUT [TABLE_IN TABLE_OUT ...]"""
import sys
import numpy as np, pandas as pd
i = sys.argv.index('--'); m = {}
for p in sys.argv[1:i]:
    z = np.load(p)
    for k, lt, lo in zip(z['key'].tolist(), z['logits_t'], z['logits_o']): m[int(k)] = (lt, lo)
for tab, out in zip(sys.argv[i + 1::2], sys.argv[i + 2::2]):
    T = pd.read_pickle(tab)
    for nm, j in (('cnnt', 0), ('cnno', 1)):
        L = np.stack([m[int(k)][j] for k in T['key']]); L = L - L.mean(1, keepdims=True); p_ = np.exp(L - L.max(1, keepdims=True)); p_ /= p_.sum(1, keepdims=True)
        for c in range(L.shape[1]): T[f'{nm}_{c}'] = L[:, c]
        T[f'{nm}_exp'] = (p_ * np.arange(L.shape[1])).sum(1); print(f'{out}: {nm} argmax acc {(L.argmax(1) == T["label"].values.astype(int)).mean():.4f}', flush=True)
    T.to_pickle(out)
