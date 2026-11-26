"""E29: value of the opponent-identity channel per game as a function of the identity network (same games: game fold 0; LightGBM own-label model cross-fitted over
the player folds, as experiments/oid_stack.py).  python chan_value.py FILE:NAME [FILE:NAME ...]"""
import os, sys
import numpy as np, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); g = np.load('data_proc/v11/games.npz'); zf = np.load('runs/cv_ABD2d0_v5/oof.npz')
prm = dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=.9, bagging_fraction=.5, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=4, seed=1)
for spec in sys.argv[1:]:
    f, name = spec.split(':'); o = np.load(f); idx = o['idx']; fold_g = o['fold']; m0 = fold_g == 0; lab = g['label'][idx].astype(int); pl = g['player'][idx]; hd = g['hd'][idx].astype(np.float32); col = g['color'][idx].astype(np.float32)
    pf = np.full(int(max(pl.max(), zf['player'].max())) + 1, -1); pf[zf['player']] = zf['fold']; fold = pf[pl]; ok = m0 & (fold >= 0) & (o['train'][:, :10].sum(1) > .5); X = np.c_[o['train'], hd, col].astype(np.float32); P = np.zeros((len(idx), 10)); r = np.random.default_rng(0)
    for fd in range(5):
        tr = ok & (fold != fd); inner = np.isin(pl, r.choice(np.unique(pl[tr]), int(.1 * len(np.unique(pl[tr]))), replace=False)); a, b = tr & ~inner, tr & inner
        bst = lgb.train(prm, lgb.Dataset(X[a], lab[a]), 600, valid_sets=[lgb.Dataset(X[b], lab[b])], callbacks=[lgb.early_stopping(40, verbose=False)]); P[ok & (fold == fd)] = bst.predict(X[ok & (fold == fd)])
    y = lab[ok]; p = P[ok]; base = np.bincount(y, minlength=10) / len(y); conf = o['train'][ok, 10]
    print(f'{name:28s} {ok.sum()} games: held-out top-1 {float(o["acc"][0][0]) if "acc" in o.files else float("nan"):.3f} | channel accuracy {np.mean(p.argmax(1) == y):.4f}, within one {np.mean(np.abs(p.argmax(1) - y) <= 1):.4f}, log-loss {-np.log(p[np.arange(len(y)), y] + 1e-9).mean():.4f} (prior {-np.log(base[y]).mean():.4f}; gain {-np.log(base[y]).mean() + np.log(p[np.arange(len(y)), y] + 1e-9).mean():+.4f}) | player posterior > .9: {np.mean(conf > .9):.3f}, > .5: {np.mean(conf > .5):.3f}', flush=True)
