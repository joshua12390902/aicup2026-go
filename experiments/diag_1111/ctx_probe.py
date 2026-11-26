"""Can the game-level part of the evidence noise be predicted from the game's own context?
Target: within-player residual of the scalar evidence, r_g = x_g - mean of the same player's OTHER games (label-free given player grouping).
Predictors: A = token content of the set models; C = A + all per-game features. Out-of-fold by player (stacker folds). R^2 on r_g."""
import os, sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import harness_q as H
from stack_cv import pool_arrays
import qfeat, qset
D = H.load('C3'); T = D['T']; z = D['z']; zc = D['zc']; y = z['label'].astype(int); pl = z['player']; fold = z['fold']
hd = np.nan_to_num(T['hd'].values.astype(float)); ok = hd < 2
pr = np.stack([np.bincount(y[fold != f], minlength=10) / (fold != f).sum() for f in range(5)])
Et = np.log(z['probs'] + 1e-9) - np.log(pr[fold]); Eo = np.log(zc['probs'] + 1e-9) - np.log(pr[fold])
x = np.zeros(len(y))
for f in range(5):
    tr = (fold != f) & ok; A_ = np.c_[Et[tr], np.ones(tr.sum())]; w = np.linalg.solve(A_.T @ A_ + 1e-3 * np.eye(11), A_.T @ y[tr]); x[fold == f] = np.c_[Et[fold == f], np.ones((fold == f).sum())] @ w
df = pd.DataFrame(dict(p=pl, x=x, ok=ok)); g = df[df.ok].groupby('p').x.agg(['sum', 'size']); n = df.p.map(g['size']).values; s = df.p.map(g['sum']).values
use = ok & (n >= 8); r = np.where(use, x - (s - x) / np.maximum(n - 1, 1), np.nan)
G = pool_arrays(T); A = qfeat.arrays(T, z['probs']); tok = qset.tokens(Et, Eo, G, A)
feat = [c for c in T.columns if c not in ('key', 'label', 'player') and T[c].dtype != object]; F = T[feat].values.astype(np.float32)
print('games used', use.sum(), 'var of r', np.nanvar(r[use]), 'token dims', tok.shape[1], 'table features', F.shape[1])
def oof(X, name):
    p = np.zeros(len(y))
    for f in range(5):
        tr = use & (fold != f); te = use & (fold == f)
        m = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, num_threads=6, verbose=-1).fit(X[tr], r[tr]); p[te] = m.predict(X[te])
    r2 = 1 - ((r[use] - p[use]) ** 2).mean() / np.var(r[use]); print(f'{name}: OOF R2 {r2:.4f}  corr {np.corrcoef(r[use], p[use])[0, 1]:.4f}'); return p
pA = oof(np.c_[x], 'scalar evidence only (regression to the mean)')
pB = oof(tok, 'token content of the set models')
pC = oof(np.c_[tok, F], 'tokens + all per-game features')
os.makedirs('data_proc/exp/diag_1111', exist_ok=True); np.savez('data_proc/exp/diag_1111/ctx_probe.npz', r=r, use=use, pA=pA, pB=pB, pC=pC, x=x)
# what remains: within-player variance of the context-adjusted evidence
for nm, p in (('raw', 0 * x), ('minus f(scalar)', pA), ('minus f(tokens)', pB), ('minus f(all)', pC)):
    print(f'{nm:18s} residual var {np.var((r - p)[use]):.3f}')
