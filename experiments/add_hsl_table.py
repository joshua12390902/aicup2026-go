"""Append per-game human-SL model outputs (src/hsl_game_logits.py npz: key, feat[13]) to a kata_games table as columns hsl_0..hsl_9, hsl_beta, hsl_beta_sd, hsl_n.
  python experiments/add_hsl_table.py data_proc/kata_gamesA.pkl data_proc/hsl_logits_hsl1_A.npz data_proc/kata_gamesA_h1.pkl"""
import sys
import numpy as np, pandas as pd
tab, npz, out = sys.argv[1:4]; T = pd.read_pickle(tab); z = np.load(npz, allow_pickle=True); keys = z['key']; F = z['feat']
keys = keys.astype(int) if np.issubdtype(keys.dtype, np.number) or str(keys[0]).lstrip('-').isdigit() else keys
pos = {k: i for i, k in enumerate(keys.tolist())}; idx = np.array([pos.get(int(k), -1) for k in T['key']]); missing = int((idx < 0).sum())
cols = [f'hsl_{i}' for i in range(10)] + ['hsl_beta', 'hsl_beta_sd', 'hsl_n']; X = np.full((len(T), len(cols)), np.nan, np.float32); X[idx >= 0] = F[idx[idx >= 0]]
for i, c in enumerate(cols): T[c] = X[:, i]
T.to_pickle(out); print(f'{out}: {len(T)} games, {missing} without hsl features, hsl argmax acc {(X[idx >= 0, :10].argmax(1) == T["label"].values[idx >= 0].astype(int)).mean():.4f}', flush=True)
