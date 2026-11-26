"""Psychometrics agent P1: can ANY raw per-game feature (question mean / SD, both sides, no pre-filtering -> suppressors allowed) predict the residual of the
current blend (label - posterior mean)?  Gate: out-of-fold R^2 >= 0.03 at n = 20; < 0.01 -> stop all work on the persistent offset.
Also the direct version: 10-class LightGBM on [blend posterior, n] with / without the raw question features -> score and log-loss."""
import os, sys, numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import harness_q as H
from common import decide
from agg_compare import scores
D = H.load('C3'); T = D['T']; z = D['z']; pl = z['player']; fold = z['fold']; Q = D['Q']; qy = D['qy']; qn = D['qn']; qp = D['qp']
pf = dict(zip(pl, fold)); qf = np.array([pf[p] for p in qp])
g, s, m = H.fam('gbm'), H.fam('set'), H.fam('set', 'mt0'); blend = .5 * g + .25 * s + .25 * m; pm = (blend * np.arange(10)).sum(1); r = qy - pm
feat = [c for c in T.columns if c not in ('key', 'label', 'player') and T[c].dtype != object]; F = T[feat].values.astype(np.float32)
import warnings; warnings.simplefilter('ignore')
QM = np.stack([np.nanmean(F[ii], 0) for _, ii in Q]); QS = np.stack([np.nanstd(F[ii], 0) for _, ii in Q])
base = np.c_[blend, qn, pm, (blend * (np.arange(10) - pm[:, None]) ** 2).sum(1)]
X1 = np.c_[base, QM, QS]; print('questions', len(qy), 'features', X1.shape[1], '| residual sd', r.std(), flush=True)
def reg(X, name):
    p = np.zeros(len(qy))
    for f in range(5):
        tr = qf != f; mdl = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.3, reg_lambda=5., num_threads=6, verbose=-1).fit(X[tr], r[tr]); p[qf == f] = mdl.predict(X[qf == f])
    print(f'{name:38s} OOF R2 all {1 - ((r - p) ** 2).mean() / r.var():+.4f} | ' + ' '.join(f'n{k} {1 - ((r - p)[qn == k] ** 2).mean() / r[qn == k].var():+.4f}' for k in (5, 10, 15, 20)), flush=True); return p
p0 = reg(base, 'regression: blend posterior only'); p1 = reg(X1, 'regression: + raw question means/SDs')
pp_ = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp_}; rb = np.random.default_rng(0); Bt = [np.concatenate([idx[p] for p in rb.choice(pp_, len(pp_))]) for _ in range(500)]
def ci(a, b): o = [(a - b)[ii].mean() for ii in Bt]; return f'{(a - b).mean():+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
def clf(X, name):
    P = np.zeros((len(qy), 10))
    for f in range(5):
        tr = qf != f; inner = np.isin(qp, np.random.default_rng(f).choice(np.unique(qp[tr]), int(.15 * len(np.unique(qp[tr]))), replace=False)); a = tr & ~inner; b = tr & inner
        bst = lgb.train(dict(objective='multiclass', num_class=10, learning_rate=.03, num_leaves=7, min_data_in_leaf=80, feature_fraction=.3, bagging_fraction=.8, bagging_freq=1, lambda_l2=5., verbose=-1, num_threads=6, seed=1), lgb.Dataset(X[a], qy[a]), 3000, valid_sets=[lgb.Dataset(X[b], qy[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); P[qf == f] = bst.predict(X[qf == f])
    sc = scores(decide(P), qy); print(f'{name:38s} score {sc.mean():.4f} logloss {-np.log(P[np.arange(len(qy)), qy] + 1e-9).mean():.4f} | ' + ' '.join(f'n{k} {sc[qn == k].mean():.3f}' for k in (5, 10, 15, 20)), flush=True); return sc, P
sb = scores(decide(blend), qy); print(f'{"blend (d1qm form)":38s} score {sb.mean():.4f} logloss {-np.log(blend[np.arange(len(qy)), qy] + 1e-9).mean():.4f}')
s0, P0 = clf(np.c_[np.log(blend + 1e-6), qn], 'restack: blend posterior + n'); s1, P1 = clf(np.c_[np.log(blend + 1e-6), qn, QM, QS], 'restack: + raw question means/SDs')
print('restack(+raw) - restack(base):', ci(s1, s0), '| restack(+raw) - blend:', ci(s1, sb), '| restack(base) - blend:', ci(s0, sb))
mix = .5 * blend + .5 * P1; sm = scores(decide(mix), qy); print('blend x .5 + restack(+raw) x .5 - blend:', ci(sm, sb))
os.makedirs('data_proc/exp/diag_1111', exist_ok=True); np.savez('data_proc/exp/diag_1111/resid_screen.npz', p0=p0, p1=p1, P0=P0, P1=P1)
