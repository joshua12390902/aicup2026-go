"""Append the out-of-fold outputs of the move-sequence Transformer (runs/<name>/oof.npz from src/seq_train.py: key, logits[10]) to a kata_games
table as stacker features: seq_0..seq_9 (centred logits), seq_exp (expected rank index), seq_max (largest probability).
  python experiments/add_seq_table.py runs/seq1/oof.npz data_proc/kata_gamesA.pkl data_proc/kata_gamesA_s1.pkl [more in/out pairs]"""
import sys
import numpy as np, pandas as pd
z = np.load(sys.argv[1], allow_pickle=False); assert z['done'].all(), 'oof.npz is incomplete (some folds missing)'; pos = {int(k): i for i, k in enumerate(z['key'].tolist())}; L = z['logits']
for tab, out in zip(sys.argv[2::2], sys.argv[3::2]):
    T = pd.read_pickle(tab); idx = np.array([pos[int(k)] for k in T['key']]); X = L[idx]; X = X - X.mean(1, keepdims=True); p = np.exp(X - X.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    for i in range(X.shape[1]): T[f'seq_{i}'] = X[:, i]
    T['seq_exp'] = (p * np.arange(X.shape[1])).sum(1); T['seq_max'] = p.max(1); T.to_pickle(out)
    print(f'{out}: {len(T)} games, seq argmax acc {(X.argmax(1) == T["label"].values.astype(int)).mean():.4f}', flush=True)
