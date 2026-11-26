"""Gate for the 'speaker-recognition back-end' line (speech agent P2): size-aware Gaussian discriminant on the question mean of ALL raw per-game features,
with covariance B + W/n (B = between players within a class, W = between games of a player), fitted on the training folds.  Compare with the blend."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import harness_q as H
from common import decide
from agg_compare import scores
D = H.load('C3'); T = D['T']; z = D['z']; y = z['label'].astype(int); pl = z['player']; fold = z['fold']; Q = D['Q']; qy = D['qy']; qn = D['qn']; qp = D['qp']
feats = [c for c in json.load(open('runs/cv_ABC3d0_v5/meta.json'))['features'] if c in T.columns]
X = T[feats].values.astype(np.float64); hd = np.nan_to_num(T['hd'].values.astype(float)); ok = hd < 2
med = np.nanmedian(X[ok], 0); X = np.where(np.isfinite(X), X, med); mu0 = X[ok].mean(0); sd0 = X[ok].std(0) + 1e-9; X = np.clip((X - mu0) / sd0, -6, 6)
keep = X[ok].std(0) > 1e-6; X = X[:, keep]; print('features', X.shape[1], 'of', len(feats), '| games', ok.sum())
pf = dict(zip(pl, fold)); qf = np.array([pf[p] for p in qp]); QM = np.stack([X[ii].mean(0) for _, ii in Q])
g, s, m = H.fam('gbm'), H.fam('set'), H.fam('set', 'mt0'); blend = .5 * g + .5 * s; blend3 = .5 * g + .25 * s + .25 * m
def fit(tr, dpca, shrink):
    Xt = X[tr]; p = pl[tr]; yy = y[tr]
    # PCA on the training games
    U, S_, Vt = np.linalg.svd(np.cov(Xt.T), hermitian=True); P = U[:, :dpca]; Z = Xt @ P
    df = pd.DataFrame(Z); df['p'] = p; grp = df.groupby('p'); M = grp.mean().values; n = grp.size().values; yp = pd.Series(yy).groupby(p).first().values
    R = Z - grp.transform('mean').values; multi = (pd.Series(n, index=grp.size().index).reindex(p).values >= 2); W = R[multi].T @ R[multi] / (multi.sum() - (n >= 2).sum())
    mu = np.stack([M[yp == k].mean(0) for k in range(10)]); big = n >= 8; C = (M[big] - mu[yp[big]]).T @ (M[big] - mu[yp[big]]) / (big.sum() - 10); B = C - W * (1 / n[big]).mean()
    ev, evec = np.linalg.eigh(B); B = (evec * np.maximum(ev, 1e-4 * ev.max())) @ evec.T
    B = (1 - shrink) * B + shrink * np.diag(np.diag(B)); W = (1 - shrink) * W + shrink * np.diag(np.diag(W)); prior = np.bincount(yp, minlength=10) / len(yp)
    return P, mu, B, W, prior
def run(dpca, shrink, scaleB=1.0):
    post = np.zeros((len(Q), 10))
    for f in range(5):
        P, mu, B, W, prior = fit(ok & (fold != f), dpca, shrink); te = np.flatnonzero(qf == f); Zq = QM[te] @ P
        for nn in np.unique(qn[te]):
            j = te[qn[te] == nn]; Si = np.linalg.inv(scaleB * B + W / nn); d = Zq[qn[te] == nn][:, None, :] - mu[None]; ll = -.5 * np.einsum('qkd,de,qke->qk', d, Si, d) + np.log(prior); ll -= ll.max(1, keepdims=True); pp = np.exp(ll); post[j] = pp / pp.sum(1, keepdims=True)
    return post
def rep(name, post):
    sc = scores(decide(post), qy); pm = (post * np.arange(10)).sum(1); ll = -np.log(post[np.arange(len(qy)), qy] + 1e-9).mean()
    print(f'{name:44s} score {sc.mean():.4f} | n5 {sc[qn == 5].mean():.3f} n10 {sc[qn == 10].mean():.3f} n15 {sc[qn == 15].mean():.3f} n20 {sc[qn == 20].mean():.3f} | logloss {ll:.4f} | RMSE n20 {np.sqrt(((pm - qy)[qn == 20] ** 2).mean()):.4f}', flush=True); return sc
pp_ = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp_}; r = np.random.default_rng(0); Bt = [np.concatenate([idx[p] for p in r.choice(pp_, len(pp_))]) for _ in range(500)]
def ci(a, b): o = [(a - b)[ii].mean() for ii in Bt]; return f'{(a - b).mean():+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
sb = rep('blend GBM .5 + set .5', blend); sb3 = rep('blend GBM .5 + set .25 + mt0 .25', blend3)
best = None
for dpca in (40, 80, 160):
    for shrink in (0.0, 0.1):
        post = run(dpca, shrink); sc = rep(f'Gaussian back-end pca{dpca} shrink{shrink}', post)
        if best is None or sc.mean() > best[0]: best = (sc.mean(), dpca, shrink, post)
_, dpca, shrink, post = best; os.makedirs('data_proc/exp/diag_1111', exist_ok=True); np.save('data_proc/exp/diag_1111/plda_post.npy', post)
print(f'best alone: pca{dpca} shrink{shrink}')
for w in (.1, .2, .3):
    mix = (1 - w) * blend3 + w * post; sm = scores(decide(mix), qy); print(f'  d1qm form x {1 - w:.1f} + Gaussian x {w:.1f}: {sm.mean():.4f}  diff {ci(sm, sb3)}')
    lmix = np.exp((1 - w) * np.log(blend3 + 1e-9) + w * np.log(post + 1e-9)); lmix /= lmix.sum(1, keepdims=True); sl = scores(decide(lmix), qy); print(f'  log-linear same weights: {sl.mean():.4f}  diff {ci(sl, sb3)}')
