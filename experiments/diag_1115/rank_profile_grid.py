"""E29: small grid over the rank-profile settings (threshold of the identifications used, prior strength, soft top-5 samples, one propagation step), measured as the
conditional information over the current 12 identity features (see rank_profile.py). One game fold of the identity features is enough: rows = D2 games.
  python rank_profile_grid.py OIDFILE"""
import os, sys
import numpy as np, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); f = sys.argv[1]; o = np.load(f); idx = o['idx']; g = np.load('data_proc/v11/games.npz'); pl = g['player'][idx].astype(np.int64); hd = g['hd'][idx].astype(int); col = g['color'][idx].astype(int); plab = o['plab']; NP = len(plab)
z = np.load('runs/cv_ABD2d0_v5/oof.npz'); zo = np.load('runs/cv_ABD2o0/oof.npz'); pf = np.full(NP, -1); pf[z['player']] = z['fold']; ti = o['topi'].astype(np.int64); tp = o['topp'].astype(np.float64); valid = o['train'][:, :10].sum(1) > .5; brate = np.bincount(plab, minlength=10) / NP
key = z['key'].astype(np.int64); pos = np.full(int(max(idx.max(), key.max())) + 1, -1); pos[idx] = np.arange(len(idx)); r = pos[key]; ok = (r >= 0); ok[ok] = valid[r[ok]] & (hd[r[ok]] <= 1); m = np.flatnonzero(ok); rr = r[m]
y = z['label'][m].astype(int); pm = z['player'][m]; fm = z['fold'][m]; base = np.c_[np.log(z['probs'][m] + 1e-9), np.log(zo['probs'][m] + 1e-9), hd[rr], col[rr], o['train'][rr]].astype(np.float32); rest = 1 - tp[rr].sum(1)
prm = dict(objective='multiclass', num_class=10, learning_rate=.08, num_leaves=31, min_data_in_leaf=100, feature_fraction=.9, bagging_fraction=.7, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=2, seed=1)
def cv(X):
    P = np.zeros((len(y), 10)); rg = np.random.default_rng(0)
    for fd in range(5):
        tr = fm != fd; inner = np.isin(pm, rg.choice(np.unique(pm[tr]), int(.1 * len(np.unique(pm[tr]))), replace=False)); a, b = tr & ~inner, tr & inner
        bst = lgb.train(prm, lgb.Dataset(X[a], y[a]), 500, valid_sets=[lgb.Dataset(X[b], y[b])], callbacks=[lgb.early_stopping(30, verbose=False)]); P[fm == fd] = bst.predict(X[fm == fd])
    return -np.log(P[np.arange(len(y)), y] + 1e-9)
def pse(d):
    u, inv = np.unique(pm, return_inverse=True); s = np.bincount(inv, weights=d); n = np.bincount(inv); return float(np.sqrt(len(u) / (len(u) - 1) * ((s - d.mean() * n) ** 2).sum()) / len(d))
def build(minp, kap, soft=False, prop=0, hd1=False, shift=False):
    c = valid & ((hd == 0) | hd1) & (tp[:, 0] >= minp)
    if soft: P_ = np.repeat(pl[c], 5); Q_ = ti[c].ravel(); W_ = tp[c].ravel(); k_ = W_ >= .05; P_, Q_, W_ = P_[k_], Q_[k_], W_[k_]
    else: P_, Q_, W_ = pl[c], ti[c, 0], tp[c, 0]
    S_ = np.where(hd[c] == 1, np.where(col[c] == 0, 1, -1), 0) if shift else np.zeros(int(c.sum()), int)   # handicap 1: Black is one rank lower. S_ = rank of the opponent minus rank of the storing player
    M = np.zeros((10, 10)); np.add.at(M, (plab[P_], plab[Q_]), W_); M = (M + M.T) / 2; M = M / M.sum(1, keepdims=True); RP = np.zeros((len(m), 10)); NS = np.zeros(len(m))
    for fd in range(5):
        k1 = pf[Q_] != fd; k2 = pf[P_] != fd; R = np.zeros((NP, 10)); np.add.at(R, (P_[k1], np.clip(plab[Q_[k1]] - S_[k1], 0, 9)), W_[k1]); np.add.at(R, (Q_[k2], np.clip(plab[P_[k2]] + S_[k2], 0, 9)), W_[k2]); n = R.sum(1); R = (R + kap * M[plab]) / (n + kap)[:, None]
        for _ in range(prop):   # one propagation step: samples are the PROFILES of the players met (still without labels of the excluded fold), not their labels
            R2 = np.zeros((NP, 10)); np.add.at(R2, P_[k1], W_[k1, None] * R[Q_[k1]]); np.add.at(R2, Q_[k2], W_[k2, None] * R[P_[k2]]); R = (R2 + kap * M[plab]) / (n + kap)[:, None]
        s = fm == fd; RP[s] = (tp[rr[s]][:, :, None] * R[ti[rr[s]]]).sum(1) + rest[s, None] * brate; NS[s] = (tp[rr[s]] * np.log1p(n[ti[rr[s]]])).sum(1)
    return np.c_[RP, NS].astype(np.float32), int(c.sum())
l0 = cv(base); print(f'{len(m)} D2 games; base = KataGo stackers + 12 identity features: log-loss {l0.mean():.4f}', flush=True)
for name, kw in (('even games only (validated on the harness)', dict(minp=.5, kap=3)), ('with handicap-1 games, no shift', dict(minp=.5, kap=3, hd1=True)), ('with handicap-1 games, shifted by one class', dict(minp=.5, kap=3, hd1=True, shift=True)), ('shifted, kappa 10', dict(minp=.5, kap=10, hd1=True, shift=True)), ('shifted, threshold 0.3', dict(minp=.3, kap=3, hd1=True, shift=True))):
    Xp, nc = build(**kw); l = cv(np.c_[base, Xp]); print(f'   {name:40s} {nc:7d} identifications: over the 12 features {np.mean(l0 - l):+.4f} +- {pse(l0 - l):.4f} nats', flush=True)
