"""Test questions hold games of ONE colour only (tests/README: 同一題內所有棋譜固定同一執色); our simulated and training questions mix colours.
Evaluation questions here: 5+ games of one colour of one player. Question GBMs trained on (a) mixed-colour questions (deployed),
(b) single-colour questions, (c) both; same features and seeds. Evidence from runs/cv_ABa0_v5.   python experiments/samecolor.py SEED"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool
from agg_compare import scores
seed = int(sys.argv[1]); cv = 'runs/cv_ABa0_v5'; TABS = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']
z = np.load(cv + '/oof.npz'); y, player, fold, key = z['label'].astype(int), z['player'], z['fold'], z['key']; M = json.load(open(cv + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)])
ev = np.log(z['probs'] + 1e-9) - np.log(pri[fold]); T = pd.concat([pd.read_pickle(t) for t in TABS]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T); col = T['color'].values.astype(int)
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; rng = np.random.default_rng(seed); Q = []
for p, ii in by.items():
    for c in (0, 1):
        jj = ii[col[ii] == c]
        if len(jj) < 5: continue
        for _ in range(2): Q.append((p, rng.choice(jj, int(rng.integers(5, min(20, len(jj)) + 1)), replace=False)))
feat = lambda S: np.stack([np.concatenate([lr_features_pool(ev[i], G, i), [col[i].mean()]]) for _, i in S])
QF = feat(Q); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); print(len(Q), 'single-colour evaluation questions, sizes', dict(zip(*np.unique([len(i) for _, i in Q], return_counts=True))), flush=True)
def questions(kind):
    r = np.random.default_rng(seed + 100); S = []
    for p, ii in by.items():
        for k in range(6):
            same = kind == 'same' or (kind == 'both' and k % 2 == 1)
            if same:
                c = int(r.integers(0, 2)); jj = ii[col[ii] == c]; jj = jj if len(jj) else ii
            else: jj = ii
            S.append((p, r.choice(jj, int(r.integers(1, len(jj) + 1)), replace=False)))
    return S
def fit(TR, cols):
    F = feat(TR)[:, cols]; Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); pls = np.unique(Tp); out = np.zeros((len(Q), NUM_CLASSES))
    for f in range(5):
        m = qf == f
        for s in range(3):
            inner = np.random.default_rng(100 * f + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != f) & ~isin; b = (Tf != f) & isin
            bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[a], Ty[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); out[m] += bst.predict(QF[m][:, cols]) / 3
    return out
BASE = np.arange(QF.shape[1] - 1); ALLC = np.arange(QF.shape[1]); R = {}
for kind in ('mixed', 'same', 'both'):
    TR = questions(kind); R[kind] = fit(TR, BASE); R[kind + '+colour'] = fit(TR, ALLC); print(' ', kind, 'done', flush=True)
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(2000)]
def boot(a, b, X):
    o = [X[a][ii].mean() - X[b][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
qc = np.array([col[i[0]] for _, i in Q])
for k in R: print(f'{k:14s} micro {S[k].mean():.4f} (as Black {S[k][qc == 0].mean():.4f}, as White {S[k][qc == 1].mean():.4f}) logloss {L[k].mean():.4f}' + ('' if k == 'mixed' else f'  - mixed: score {boot(k, "mixed", S)}  logloss {boot(k, "mixed", L)}'), flush=True)
