"""2026-11-11 (user: "pseudo labels or self-supervised?"): does a label-free STYLE representation carry the part of the error that the question
models cannot see, i.e. do players with a similar style share the same label-vs-play offset?  Training data only.
Style vector = TF-IDF opening fingerprints (experiments/overlap_check.py; no rank labels, no engine): for every training player from all their games,
for every harness question (C3 pipeline 0, mode e) from the question's own games. For each question the 20 most similar players of the OTHER folds:
similarity-weighted mean of their labels and of their residuals (label - posterior mean of the d1qm-form blend on their own questions, out of fold).
Reports the correlation of the question's residual with the neighbours' residual / label surprise, and the RMSE / score effect of the best correction.
  AICUP_PROC=data_proc/v11 python experiments/style_nbr.py"""
import os, sys
import numpy as np, pandas as pd, scipy.sparse as sp
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'diag_1111')); from harness_q import *
src = open('experiments/overlap_check.py').read(); exec(src[src.index('K = 20'):src.index('g = np.load')]); exec(src[src.index('def bag('):src.index('rng = np.random')])
root = os.environ.get('AICUP_PROC', 'data_proc/v11'); g = np.load(os.path.join(root, 'games.npz')); mv = np.load(os.path.join(root, 'moves.npy'), mmap_mode='r'); ptr, nm, gcol, gpl = g['move_ptr'], g['n_moves'], g['color'].astype(np.int64), g['player']
def fp(keys):
    out = []
    for a in range(0, len(keys), 200000):
        k = keys[a:a + 200000]; ar = np.arange(K); M = np.asarray(mv[np.minimum(ptr[k, None] + ar, len(mv) - 1)]).astype(np.int64); M[ar[None] >= nm[k][:, None]] = -1; out.append(tokens(M, gcol[k]))
    return np.concatenate(out)
H = load(); T, Q, qy, qn, z = H['T'], H['Q'], H['qy'], H['qn'], H['z']; key = z['key'].astype(int); fold = z['fold']; pl = z['player']
pid = np.array(sorted(H['by'])); pidx = {p: i for i, p in enumerate(pid)}; pfold = np.array([int(fold[H['by'][p][0]]) for p in pid]); plab = np.array([H['py'][p] for p in pid])
allk = np.flatnonzero(np.isin(gpl, pid)); TOK = fp(allk); PB = bag(np.array([pidx[int(p)] for p in gpl[allk]]), TOK, len(pid)); idf = np.log((1 + len(pid)) / (1 + np.asarray((PB > 0).sum(0)).ravel())) + 1; PBn = norm(PB, idf)
qrow = np.concatenate([np.full(len(i), j) for j, (_, i) in enumerate(Q)]); QB = bag(qrow, fp(key[np.concatenate([i for _, i in Q])]), len(Q)); QBn = norm(QB, idf)
G, S, M_ = fam('gbm'), fam('set'), fam('set', 'mt0'); B = .5 * G + .25 * S + .25 * M_; E = B @ np.arange(10); res = qy - E; qp = np.array([p for p, _ in Q]); qf = np.array([pfold[pidx[p]] for p in qp])
pres = pd.Series(res).groupby(qp).mean(); pr = np.array([pres.get(p, np.nan) for p in pid])   # player-level residual (their own questions, out of fold)
nb_res = np.zeros(len(Q)); nb_lab = np.zeros(len(Q)); nb_sim = np.zeros(len(Q)); k = 20
for f in range(5):
    qi = np.flatnonzero(qf == f); cand = np.flatnonzero((pfold != f) & np.isfinite(pr)); Sm = (QBn[qi] @ PBn[cand].T).toarray()
    top = np.argpartition(-Sm, k, axis=1)[:, :k]; w = np.take_along_axis(Sm, top, 1) + 1e-9; nb_res[qi] = (w * pr[cand][top]).sum(1) / w.sum(1); nb_lab[qi] = (w * plab[cand][top]).sum(1) / w.sum(1); nb_sim[qi] = w.mean(1)
print(f'{len(Q)} questions; mean similarity of the 20 nearest players {nb_sim.mean():.3f}; sd of the question residual {res.std():.3f}')
c = lambda a, b: np.corrcoef(a, b)[0, 1]
print(f'corr(question residual, neighbours\' mean residual) = {c(res, nb_res):+.4f}   | by size: ' + ' '.join(f'n{n} {c(res[qn == n], nb_res[qn == n]):+.3f}' for n in (5, 10, 15, 20)))
print(f'corr(question residual, neighbours\' mean label - own posterior mean) = {c(res, nb_lab - E):+.4f};  corr(label, neighbours\' mean label) = {c(qy, nb_lab):+.3f} (the style vector also knows the level)')
# out-of-fold linear correction of the posterior mean
from sklearn.linear_model import LinearRegression
X = np.stack([E, nb_res, nb_lab, nb_sim], 1); pred = np.zeros(len(Q)); pred0 = np.zeros(len(Q))
for f in range(5):
    tr, te = qf != f, qf == f; pred[te] = LinearRegression().fit(X[tr], qy[tr]).predict(X[te]); pred0[te] = LinearRegression().fit(X[tr][:, :1], qy[tr]).predict(X[te][:, :1])
rm = lambda e: ' '.join(f'n{n} {np.sqrt(((e - qy)[qn == n] ** 2).mean()):.4f}' for n in (5, 10, 15, 20))
print('RMSE posterior mean (recalibrated):', rm(pred0)); print('RMSE + neighbour residual / label / similarity:', rm(pred), '| relative', ' '.join(f'n{n} {np.sqrt(((pred - qy)[qn == n] ** 2).mean()) / np.sqrt(((pred0 - qy)[qn == n] ** 2).mean()) - 1:+.4f}' for n in (5, 10, 15, 20)))
