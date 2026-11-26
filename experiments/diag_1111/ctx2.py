"""Game-context normalisation probe.
In one game the target-only and the opponent-only evidence move together (within-player cov 1.16 class^2): a shared game-level component c_g.
Target for a label-free model: s_g = mean of the two within-player (leave-one-out) residuals.  M0: predictors = the two scalars only (regression to
the mean); M1: all per-game features.  Then: does the predicted context reduce the question-level error of a linear read-out?"""
import os, sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_q as H
D = H.load('C3'); T = D['T']; z = D['z']; zc = D['zc']; y = z['label'].astype(int); pl = z['player']; fold = z['fold']; key = z['key'].astype(int)
zt = np.load('runs/cv_ABC3tonly0/oof.npz'); assert (zt['key'].astype(int) == key).all()
hd = np.nan_to_num(T['hd'].values.astype(float)); ok = hd < 2
pr = np.stack([np.bincount(y[fold != f], minlength=10) / (fold != f).sum() for f in range(5)])
def scal(zz):
    E = np.log(zz['probs'] + 1e-9) - np.log(pr[fold]); x = np.zeros(len(y))
    for f in range(5):
        tr = (fold != f) & ok; A_ = np.c_[E[tr], np.ones(tr.sum())]; w = np.linalg.solve(A_.T @ A_ + 1e-3 * np.eye(11), A_.T @ y[tr]); x[fold == f] = np.c_[E[fold == f], np.ones((fold == f).sum())] @ w
    return x
xt, xo, xf = scal(zt), scal(zc), scal(z)
df = pd.DataFrame(dict(p=pl, xt=xt, xo=xo, ok=ok)); n = df[df.ok].groupby('p').xt.transform('size').reindex(df.index).fillna(0).values
def loo(x):
    s = pd.Series(np.where(ok, x, 0.0)).groupby(pl).transform('sum').values; return x - (s - x) / np.maximum(n - 1, 1)
use = ok & (n >= 8); s_g = np.where(use, (loo(xt) + loo(xo)) / 2, np.nan)
feat = [c for c in T.columns if c not in ('key', 'label', 'player') and T[c].dtype != object]; F = T[feat].values.astype(np.float32)
ctx_cols = [c for c in feat if c.startswith(('g_', 'e_')) or c in ('n_moves', 'color', 'hd', 'hd1') or any(k in c for k in ('ent_main', 'sstd', 'undec', 'close', 'dist', 'local', 'tenuki', 'line', 'lost_frac', 'won_frac', 'ac1', 'streak'))]
print('games used', use.sum(), 'var s_g', np.nanvar(s_g[use]), '| all features', len(feat), '| context-only features', len(ctx_cols))
def oof(X, name, tgt=s_g):
    p = np.zeros(len(y))
    for f in range(5):
        tr = use & (fold != f); m = lgb.LGBMRegressor(n_estimators=500, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, num_threads=6, verbose=-1).fit(X[tr], tgt[tr]); p[fold == f] = m.predict(X[fold == f])
    print(f'{name}: OOF R2 {1 - ((tgt[use] - p[use]) ** 2).mean() / np.var(tgt[use]):.4f}'); return p
c0 = oof(np.c_[xt, xo], 'M0 two scalars')
cC = oof(T[ctx_cols].values.astype(np.float32), 'MC context-only features')
c1 = oof(np.c_[xt, xo, F], 'M1 scalars + all features')
os.makedirs('data_proc/exp/diag_1111', exist_ok=True); np.savez('data_proc/exp/diag_1111/ctx2.npz', c0=c0, cC=cC, c1=c1, s=s_g, use=use, xt=xt, xo=xo, xf=xf)
# question-level linear read-out: label ~ means over the question's games, cross-fitted by player fold
Q = D['Q']; qy = D['qy']; qn = D['qn']; qp = D['qp']; pf = dict(zip(pl, fold)); qf = np.array([pf[p] for p in qp])
def qmean(v): return np.array([v[ii].mean() for _, ii in Q])
cols = {'full': qmean(xf), 't': qmean(xt), 'o': qmean(xo), 'c0': qmean(c0), 'cC': qmean(cC), 'c1': qmean(c1)}
def rmse(names):
    X = np.c_[[cols[k] for k in names] + [np.ones(len(qy))]].T; p = np.zeros(len(qy))
    for f in range(5):
        for s in (5, 10, 15, 20):
            tr = (qf != f) & (qn == s); te = (qf == f) & (qn == s); w = np.linalg.lstsq(X[tr], qy[tr], rcond=None)[0]; p[te] = X[te] @ w
    return [np.sqrt(((p - qy)[qn == s] ** 2).mean()) for s in (5, 10, 15, 20)] + [np.sqrt(((p - qy) ** 2).mean())]
for names in (['full'], ['full', 't', 'o'], ['full', 't', 'o', 'c0'], ['full', 't', 'o', 'cC'], ['full', 't', 'o', 'c1'], ['full', 't', 'o', 'c0', 'cC', 'c1']):
    print(f'{"+".join(names):28s} RMSE n5/10/15/20/all: ' + ' '.join(f'{v:.4f}' for v in rmse(names)))
