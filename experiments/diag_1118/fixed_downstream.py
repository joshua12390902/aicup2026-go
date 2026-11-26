"""2026-11-18: what happens when the identification gets stronger or weaker and NOTHING downstream is refitted? (validation of the "full-data refit": test games
could be identified by networks trained on all training games, while the fusion parameters and the channel stay those fitted on the 80% fold networks.)
The yardstick of experiments/diag_1115/chan_value_cond3.py (per-game log-loss of a LightGBM on the KataGo stackers' out-of-fold posteriors + the 12 identity summary
features, cross-fitted by player), with one change: every model is fitted on the features of the REFERENCE file and scores the held-out players' rows with the
features of each file. Per-fold files: fold-0 games only.
  [SEEDS=1,2,3] [THREADS=4] python -I experiments/diag_1118/fixed_downstream.py REF:NAME FILE:NAME [FILE:NAME ...]
Printed per file: conditional information with the reference model (fixed downstream), the paired difference to the reference, and - for comparison - the same
with the model refitted on the file's own features (what a harness arm measures)."""
import os, sys
import numpy as np, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); g = np.load('data_proc/v11/games.npz'); z = np.load('runs/cv_ABD2d0_v5/oof.npz'); zo = np.load('runs/cv_ABD2o0/oof.npz'); assert (z['key'] == zo['key']).all()
SEEDS = [int(v) for v in os.environ.get('SEEDS', '1,2,3').split(',')]; TH = int(os.environ.get('THREADS', '4'))
key = z['key'].astype(np.int64); y = z['label'].astype(int); pl = z['player']; fold = z['fold']; hd = g['hd'][key].astype(np.float32); col = g['color'][key].astype(np.float32)
specs = [s.split(':') for s in sys.argv[1:]]; O = [np.load(f) for f, _ in specs]; rows = np.ones(len(key), bool); F = []
for o in O:
    pos = np.full(int(max(o['idx'].max(), key.max())) + 1, -1); pos[o['idx']] = np.arange(len(o['idx'])); r = pos[key]; okf = r >= 0; t = np.zeros((len(key), 12), np.float32); t[okf] = o['train'][r[okf]]
    rows &= okf & (t[:, :10].sum(1) > .5); F.append(t)
m = np.flatnonzero(rows & (hd <= 1)); base = np.c_[np.log(z['probs'][m] + 1e-9), np.log(zo['probs'][m] + 1e-9), hd[m], col[m]].astype(np.float32); ym, pm, fm = y[m], pl[m], fold[m]; ar = np.arange(len(ym))
XS = [np.c_[base, t[m]] for t in F]
def cv(seed, Xfit, Xev):   # models fitted on Xfit (other players), per-game log-loss of the held-out players with each matrix of Xev
    prm = dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=.9, bagging_fraction=.7, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=TH, seed=seed)
    P = [np.zeros((len(ym), 10)) for _ in Xev]; r = np.random.default_rng(seed)
    for fd in range(5):
        tr = fm != fd; u = np.unique(pm[tr]); inner = np.isin(pm, r.choice(u, int(.1 * len(u)), replace=False)); a, b = tr & ~inner, tr & inner
        bst = lgb.train(prm, lgb.Dataset(Xfit[a], ym[a]), 800, valid_sets=[lgb.Dataset(Xfit[b], ym[b])], callbacks=[lgb.early_stopping(40, verbose=False)])
        for P_, X_ in zip(P, Xev): P_[fm == fd] = bst.predict(X_[fm == fd])
    return [-np.log(P_[ar, ym] + 1e-9) for P_ in P]
def pse(d):   # standard error of a mean over games, clustered by player
    u, inv = np.unique(pm, return_inverse=True); sm = np.bincount(inv, weights=d); n = np.bincount(inv); return float(np.sqrt(len(u) / (len(u) - 1) * ((sm - d.mean() * n) ** 2).sum()) / len(d))
lb = np.mean([cv(s, base, [base])[0] for s in SEEDS], 0); print(f'{len(m)} D2 games with identity features in all files; {len(SEEDS)} seed(s); KataGo stackers alone: log-loss {lb.mean():.4f}', flush=True)
fx = [np.mean(v, 0) for v in zip(*[cv(s, XS[0], XS) for s in SEEDS])]   # fixed downstream: the reference model on every file's features
print(f'   {specs[0][1]:12s} (reference)       conditional information {np.mean(lb - fx[0]):+.4f} +- {pse(lb - fx[0]):.4f} nats | largest player posterior > .9: {np.mean(F[0][m, 10] > .9):.3f}, > .5: {np.mean(F[0][m, 10] > .5):.3f}', flush=True)
for i in range(1, len(XS)):
    own = np.mean([cv(s, XS[i], [XS[i]])[0] for s in SEEDS], 0); d = fx[0] - fx[i]; e = fx[0] - own; q = own - fx[i]
    print(f'   {specs[i][1]:12s} FIXED downstream: {np.mean(lb - fx[i]):+.4f}, over the reference {d.mean():+.4f} +- {pse(d):.4f} (z {d.mean() / pse(d):+.1f}) | REFITTED on its own features: {np.mean(lb - own):+.4f}, over the reference {e.mean():+.4f} +- {pse(e):.4f} | fixed minus refitted {q.mean():+.4f} +- {pse(q):.4f} | > .9: {np.mean(F[i][m, 10] > .9):.3f}, > .5: {np.mean(F[i][m, 10] > .5):.3f}', flush=True)
