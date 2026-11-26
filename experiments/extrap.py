"""Does the question-level model extrapolate to question sizes it was not trained on? The test questions have 5/10/15/20 games; the analysed
training players have 6 (median), validation players 14-16, so the deployed question GBMs have seen few 13-16 game questions and no 20-game one,
while their features include the evidence sum (mean x n), log n and log total moves.
Proxy: evaluation questions of 13-16 games (players with >= 14 analysed games), question models trained on questions of at most 7 / at most 10
games / all sizes (the deployed setting), with (a) all features, (b) size-free features (no evidence sum, no log n, no log moves), (c) a
logistic regression on all features. Fold-crossed over players; evidence from runs/cv_ABa0_v5.
  python experiments/extrap.py SEED"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool
from agg_compare import scores
seed = int(sys.argv[1]); cv = 'runs/cv_ABa0_v5'; TABS = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']
z = np.load(cv + '/oof.npz'); y, player, fold, key = z['label'].astype(int), z['player'], z['fold'], z['key']; M = json.load(open(cv + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)])
ev = np.log(z['probs'] + 1e-9) - np.log(pri[fold]); G = pool_arrays(pd.concat([pd.read_pickle(t) for t in TABS]).drop_duplicates('key').set_index('key').loc[key].reset_index())
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; rng = np.random.default_rng(seed); Q = []
for p, ii in by.items():
    if len(ii) < 14: continue
    for _ in range(3): Q.append((p, rng.choice(ii, min(len(ii), int(rng.integers(13, 17))), replace=False)))
QF = np.stack([lr_features_pool(ev[i], G, i) for _, i in Q]); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q])
print(len(Q), 'evaluation questions of', sorted(set(len(i) for _, i in Q)), 'games from', len(set(qp)), 'players', flush=True)
INV = np.array([j for j in range(QF.shape[1]) if not (10 <= j < 20 or j == 30 or j == QF.shape[1] - 1)])  # without evidence sum, log n, log total moves
def questions(cap):
    r = np.random.default_rng(seed + 100); T = []
    for p, ii in by.items():
        for _ in range(6):
            n = int(r.integers(1, min(len(ii), cap) + 1)); T.append((p, r.choice(ii, n, replace=False)))
    return T
def fit(TR, cols, kind):
    F = np.stack([lr_features_pool(ev[i], G, i) for _, i in TR])[:, cols]; Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); pls = np.unique(Tp); out = np.zeros((len(Q), NUM_CLASSES))
    for f in range(5):
        m = qf == f
        if kind == 'lr':
            sc = StandardScaler().fit(F[Tf != f]); out[m] = LogisticRegression(C=0.3, max_iter=2000).fit(sc.transform(F[Tf != f]), Ty[Tf != f]).predict_proba(sc.transform(QF[m][:, cols])); continue
        for s in range(3):
            inner = np.random.default_rng(100 * f + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != f) & ~isin; b = (Tf != f) & isin
            bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[a], Ty[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); out[m] += bst.predict(QF[m][:, cols]) / 3
    return out
ALL = np.arange(QF.shape[1]); R = {}
for cap, cname in ((7, 'le7'), (10, 'le10'), (99, 'all')):
    TR = questions(cap); print(f'training questions {cname}: sizes up to {max(len(i) for _, i in TR)}, {sum(len(i) >= 13 for _, i in TR)} of {len(TR)} have >= 13 games', flush=True)
    for cols, fname, kind in ((ALL, 'full', 'gbm'), (INV, 'sizefree', 'gbm'), (ALL, 'full', 'lr')):
        R[f'{cname}/{kind}-{fname}'] = fit(TR, cols, kind)
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}
r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(2000)]
def boot(a, b, X):
    o = [X[a][ii].mean() - X[b][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
for k in R: print(f'{k:22s} micro {S[k].mean():.4f} logloss {L[k].mean():.4f} exact {(decide(R[k]) == qy).mean():.3f}', flush=True)
for a, b in [('all/gbm-full', 'le10/gbm-full'), ('all/gbm-full', 'le7/gbm-full'), ('le10/gbm-sizefree', 'le10/gbm-full'), ('le7/gbm-sizefree', 'le7/gbm-full'), ('le7/lr-full', 'le7/gbm-full'), ('all/gbm-sizefree', 'all/gbm-full'), ('all/lr-full', 'all/gbm-full')]:
    print(f'{a} - {b}: score {boot(a, b, S)}  logloss {boot(a, b, L)}', flush=True)
