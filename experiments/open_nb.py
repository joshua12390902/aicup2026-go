"""Opening style as a rank signal of its own (no KataGo, all 1M games): multinomial naive Bayes on the opening-fingerprint tokens of a game
(experiments/fp.py), fold-crossed over players with the stacker folds -> per-game log-likelihood of the 10 ranks, out-of-fold for every
training game: data_proc/exp/open_nb.npy [N, 10]. Prints the single-game and pooled-per-player quality of this signal alone.
  AICUP_PROC=data_proc/v11 python experiments/open_nb.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy.sparse as sp
from common import score_metric
from fp import tokens, K, NB
g = np.load(os.path.join(os.environ.get('AICUP_PROC', 'data_proc/v11'), 'games.npz')); player, color, n_moves, ptr, hd, y = g['player'], g['color'].astype(np.int64), g['n_moves'], g['move_ptr'], g['hd'], g['label'].astype(int)
mv = np.load(os.path.join(os.environ.get('AICUP_PROC', 'data_proc/v11'), 'moves.npy'), mmap_mode='r'); N = len(player); ar = np.arange(K)
M = np.asarray(mv[np.minimum(ptr[:-1, None] + ar, len(mv) - 1)]).astype(np.int64); M[ar[None] >= n_moves[:, None]] = -1; TOK = tokens(M, color); nt = TOK.shape[1]
fo = pd.read_csv('runs/cv_AB_v5/folds.csv').set_index('player')['fold']; fold = fo.reindex(player).values.astype(int)
X = sp.csr_matrix((np.ones(N * nt, np.float32), (np.repeat(np.arange(N), nt), TOK.ravel())), shape=(N, NB)); Y = sp.csr_matrix((np.ones(N, np.float32), (np.arange(N), y)), shape=(N, 10))
out = np.zeros((N, 10), np.float32); alpha = float(os.environ.get('NB_ALPHA', 0.5))
for f in range(5):
    tr = fold != f; C = (Y[tr].T @ X[tr]).toarray().astype(np.float64)  # [10, NB] token counts per class
    seen = C.sum(0) > 0; lp = np.log((C + alpha) / (C.sum(1, keepdims=True) + alpha * seen.sum())); lp[:, ~seen] = 0.0  # tokens never seen in training carry no evidence
    out[~tr] = (X[~tr] @ lp.T).astype(np.float32); print(f'fold {f} done', flush=True)
np.save('data_proc/exp/open_nb.npy', out)
pri = np.bincount(y, minlength=10) / N; Z = out + np.log(pri); acc = (Z.argmax(1) == y).mean(); print(f'single game: argmax accuracy {acc:.4f} (always the largest class {pri.max():.4f}), metric {score_metric(Z.argmax(1), y):.4f}')
d = pd.DataFrame(out); d['p'] = player; G = d.groupby('p'); m = G.mean().values; n = G.size().values; py = pd.Series(y).groupby(player).first().values; pp = np.bincount(py, minlength=10) / len(py)
for T in (1, 3, 10, 30):
    Zp = m * np.minimum(n, 15)[:, None] / T + np.log(pp); print(f'per player (all games, evidence of at most 15 games, temperature {T}): accuracy {(Zp.argmax(1) == py).mean():.4f}, metric {score_metric(Zp.argmax(1), py):.4f}   (prior alone: metric {score_metric(np.full(len(py), pp.argmax()), py):.4f})')
