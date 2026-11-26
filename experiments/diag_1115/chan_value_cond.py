"""E29 (design review 2026-11-15): per-game value of the opponent-identity features CONDITIONAL on what the question models already have - the out-of-fold
posteriors of the KataGo stackers on the own side (runs/cv_ABD2d0_v5) and on the opponent side (runs/cv_ABD2o0). Style-like identity signals duplicate part of
that evidence, so the unconditional number (chan_value.py) overstates them.  Rows: the D2 games (254,871) that have identity features in every file given
(per-fold files: their own game fold). LightGBM cross-fitted over the player folds; information = log-loss of the base model minus log-loss with the 12 identity
features added; standard error from the per-player mean differences.
  python chan_value_cond.py FILE:NAME [FILE:NAME ...]"""
import os, sys
import numpy as np, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); g = np.load('data_proc/v11/games.npz'); z = np.load('runs/cv_ABD2d0_v5/oof.npz'); zo = np.load('runs/cv_ABD2o0/oof.npz'); assert (z['key'] == zo['key']).all()
key = z['key'].astype(np.int64); y = z['label'].astype(int); pl = z['player']; fold = z['fold']; hd = g['hd'][key].astype(np.float32); col = g['color'][key].astype(np.float32)
specs = [s.split(':') for s in sys.argv[1:]]; O = [np.load(f) for f, _ in specs]; rows = np.ones(len(key), bool); F = []
for o in O:
    pos = np.full(int(max(o['idx'].max(), key.max())) + 1, -1); pos[o['idx']] = np.arange(len(o['idx'])); r = pos[key]; okf = r >= 0; t = np.zeros((len(key), 12), np.float32); t[okf] = o['train'][r[okf]]
    valid = okf & (t[:, :10].sum(1) > .5); rows &= valid; F.append(t)
m = np.flatnonzero(rows & (hd <= 1)); base = np.c_[np.log(z['probs'][m] + 1e-9), np.log(zo['probs'][m] + 1e-9), hd[m], col[m]].astype(np.float32); ym, pm, fm = y[m], pl[m], fold[m]
prm = dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=.9, bagging_fraction=.7, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=4, seed=1)
def cv(X):
    P = np.zeros((len(ym), 10)); r = np.random.default_rng(0)
    for fd in range(5):
        tr = fm != fd; inner = np.isin(pm, r.choice(np.unique(pm[tr]), int(.1 * len(np.unique(pm[tr]))), replace=False)); a, b = tr & ~inner, tr & inner
        bst = lgb.train(prm, lgb.Dataset(X[a], ym[a]), 800, valid_sets=[lgb.Dataset(X[b], ym[b])], callbacks=[lgb.early_stopping(40, verbose=False)]); P[fm == fd] = bst.predict(X[fm == fd])
    return -np.log(P[np.arange(len(ym)), ym] + 1e-9)
def pse(d):   # standard error of a mean over games, clustered by player
    u, inv = np.unique(pm, return_inverse=True); s = np.bincount(inv, weights=d); n = np.bincount(inv); return float(np.sqrt(len(u) / (len(u) - 1) * ((s - d.mean() * n) ** 2).sum()) / len(d))
lb = cv(base); pri = np.bincount(ym, minlength=10) / len(ym); print(f'{len(m)} D2 games with identity features in all files; KataGo stackers alone: log-loss {lb.mean():.4f} (prior {-np.log(pri[ym]).mean():.4f}; information {-np.log(pri[ym]).mean() - lb.mean():.4f} nats)', flush=True); L = {}
for (f, name), t in zip(specs, F):
    l = cv(np.c_[base, t[m]]); L[name] = l; lu = cv(np.c_[t[m], hd[m], col[m]].astype(np.float32)); print(f'   {name:34s} conditional information {np.mean(lb - l):+.4f} +- {pse(lb - l):.4f} nats | unconditional (identity features alone) {-np.log(pri[ym]).mean() - lu.mean():+.4f} | largest player posterior > .9: {np.mean(t[m, 10] > .9):.3f}', flush=True)
names = list(L)
for a in names[1:]: d = L[names[0]] - L[a]; print(f'   {a} over {names[0]}: {d.mean():+.4f} +- {pse(d):.4f} nats (conditional)')
