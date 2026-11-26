"""E35 (2026-11-15; copy of chan_value_cond.py with the fixes asked by the design judges): per-game value of opponent-identity features CONDITIONAL on what the
question models already have (out-of-fold posteriors of the KataGo stackers on the own side, runs/cv_ABD2d0_v5, and on the opponent side, runs/cv_ABD2o0).
Changes: the mean over several seeds (LightGBM seed and inner early-stopping split; the single-seed numbers moved by 0.001-0.002 between runs), the same rows in
the same order for every file, no unconditional fit, the difference between files split by the opponent's colour and by the storing player's handicap cell.
Rows: the D2 games (handicap <= 1) that have identity features in every file given (per-fold files: their own game fold).
  [SEEDS=1,2,3] [THREADS=4] python chan_value_cond3.py FILE:NAME [FILE:NAME ...]        the first file is the reference of the paired differences"""
import os, sys
import numpy as np, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); g = np.load('data_proc/v11/games.npz'); z = np.load('runs/cv_ABD2d0_v5/oof.npz'); zo = np.load('runs/cv_ABD2o0/oof.npz'); assert (z['key'] == zo['key']).all()
SEEDS = [int(v) for v in os.environ.get('SEEDS', '1,2,3').split(',')]; TH = int(os.environ.get('THREADS', '4'))
key = z['key'].astype(np.int64); y = z['label'].astype(int); pl = z['player']; fold = z['fold']; hd = g['hd'][key].astype(np.float32); col = g['color'][key].astype(np.float32)
specs = [s.split(':') for s in sys.argv[1:]]; O = [np.load(f) for f, _ in specs]; rows = np.ones(len(key), bool); F = []
for o in O:
    pos = np.full(int(max(o['idx'].max(), key.max())) + 1, -1); pos[o['idx']] = np.arange(len(o['idx'])); r = pos[key]; okf = r >= 0; t = np.zeros((len(key), 12), np.float32); t[okf] = o['train'][r[okf]]
    valid = okf & (t[:, :10].sum(1) > .5); rows &= valid; F.append(t)
m = np.flatnonzero(rows & (hd <= 1)); base = np.c_[np.log(z['probs'][m] + 1e-9), np.log(zo['probs'][m] + 1e-9), hd[m], col[m]].astype(np.float32); ym, pm, fm = y[m], pl[m], fold[m]
def cv(X, seed):
    prm = dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=.9, bagging_fraction=.7, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=TH, seed=seed)
    P = np.zeros((len(ym), 10)); r = np.random.default_rng(seed)
    for fd in range(5):
        tr = fm != fd; u = np.unique(pm[tr]); inner = np.isin(pm, r.choice(u, int(.1 * len(u)), replace=False)); a, b = tr & ~inner, tr & inner
        bst = lgb.train(prm, lgb.Dataset(X[a], ym[a]), 800, valid_sets=[lgb.Dataset(X[b], ym[b])], callbacks=[lgb.early_stopping(40, verbose=False)]); P[fm == fd] = bst.predict(X[fm == fd])
    return -np.log(P[np.arange(len(ym)), ym] + 1e-9)
def pse(d, s=None):   # standard error of a mean over games, clustered by player
    if s is not None: d = d[s]; p_ = pm[s]
    else: p_ = pm
    u, inv = np.unique(p_, return_inverse=True); sm = np.bincount(inv, weights=d); n = np.bincount(inv); return float(np.sqrt(len(u) / (len(u) - 1) * ((sm - d.mean() * n) ** 2).sum()) / len(d))
lb = np.mean([cv(base, s) for s in SEEDS], 0); pri = np.bincount(ym, minlength=10) / len(ym)
print(f'{len(m)} D2 games with identity features in all files; {len(SEEDS)} seed(s); KataGo stackers alone: log-loss {lb.mean():.4f} (prior {-np.log(pri[ym]).mean():.4f})', flush=True); L = {}
for (f, name), t in zip(specs, F):
    X = np.c_[base, t[m]]; ls = [cv(X, s) for s in SEEDS]; l = np.mean(ls, 0); L[name] = l
    print(f'   {name:30s} conditional information {np.mean(lb - l):+.4f} +- {pse(lb - l):.4f} nats (per seed ' + ' '.join(f'{np.mean(lb - l_):+.4f}' for l_ in ls) + f') | largest player posterior > .9: {np.mean(t[m, 10] > .9):.3f}, > .5: {np.mean(t[m, 10] > .5):.3f}', flush=True)
names = list(L); oc = 1 - col[m]   # colour of the OPPONENT side
for a in names[1:]:
    d = L[names[0]] - L[a]; print(f'   {a} over {names[0]}: {d.mean():+.4f} +- {pse(d):.4f} nats (z {d.mean() / pse(d):+.1f}) | opponent Black {d[oc == 0].mean():+.4f} +- {pse(d, oc == 0):.4f}, opponent White {d[oc == 1].mean():+.4f} +- {pse(d, oc == 1):.4f} | even {d[hd[m] == 0].mean():+.4f}, handicap-1 {d[hd[m] == 1].mean():+.4f}')
