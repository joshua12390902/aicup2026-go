"""Two-channel question level: next to the evidence of the full per-game stacker (runs/cv_ABa0_v5), the pooled evidence of a target-only
stacker (runs/cv_ABt) and of an opponent-only stacker (runs/cv_ABo), each as mean / sum / spread over the games, split by even and handicap
games for the opponent channel; the question GBM can then trust the opponent channel more as the question grows (its persistent player
offset is half the target's: experiments in PLAN 2026-11-05). Same questions and models as blend_cv.py.   python experiments/twochan.py SEED"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool, lr_features
from agg_compare import scores, macro
seed = int(sys.argv[1]); TABS = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']
def ev_of(cv, key0=None):
    z = np.load(cv + '/oof.npz'); M = json.load(open(cv + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); e = np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']])
    if key0 is not None: assert (z['key'] == key0).all()
    return z, e
z, ev = ev_of('runs/cv_ABa0_v5'); y, player, fold, key = z['label'].astype(int), z['player'], z['fold'], z['key']; _, evt = ev_of('runs/cv_ABt', key); zo, evo = ev_of('runs/cv_ABo', key)
T = pd.concat([pd.read_pickle(t) for t in TABS]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T); HD = T['hd'].values.astype(int)
print('single game: full', round(float((z['probs'].argmax(1) == y).mean()), 4), 'target-only', round(float((np.load('runs/cv_ABt/oof.npz')['probs'].argmax(1) == y).mean()), 4), 'opponent-only', round(float((zo['probs'].argmax(1) == y).mean()), 4), flush=True)
def chan(E, ii):
    eq = HD[ii] == 0; a = lr_features(E[ii], len(ii)); b = lr_features(E[ii][eq], int(eq.sum())) if eq.any() else np.zeros(len(a)); return np.concatenate([a, b[:10], [eq.mean()]])
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; rng = np.random.default_rng(seed); Q = []; TR = []
for p, ii in by.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
for p, ii in by.items():
    for _ in range(6):
        n = int(rng.integers(1, len(ii) + 1)); TR.append((p, rng.choice(ii, n, replace=False)))
def feats(S): return np.stack([lr_features_pool(ev[i], G, i) for _, i in S]), np.stack([chan(evt, i) for _, i in S]), np.stack([chan(evo, i) for _, i in S])
FT = feats(TR); FQ = feats(Q); Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); pls = np.unique(Tp)
def gbm(F, QF):
    pg = np.zeros((len(Q), NUM_CLASSES))
    for f in range(5):
        m = qf == f
        for s in range(5):
            inner = np.random.default_rng(100 * f + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != f) & ~isin; b = (Tf != f) & isin
            bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[a], Ty[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[m] += bst.predict(QF[m]) / 5
    return pg
SETS = {'base (full evidence)': [0], 'target + opponent channels only': [1, 2], 'opponent channel only': [2], 'target channel only': [1], 'base + opponent': [0, 2], 'base + target + opponent': [0, 1, 2]}; R = {}
for k, ix in SETS.items(): R[k] = gbm(np.hstack([FT[j] for j in ix]), np.hstack([FQ[j] for j in ix])); print('  done:', k, flush=True)
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(2000)]
def boot(a, b, X):
    o = [X[a][ii].mean() - X[b][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
base = 'base (full evidence)'
for k in R: print(f'{k:32s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} | n<=7 {S[k][qn <= 7].mean():.3f} n 8-11 {S[k][(qn > 7) & (qn <= 11)].mean():.3f} n>=12 {S[k][qn >= 12].mean():.3f}' + ('' if k == base else f' | - base: score {boot(k, base, S)} logloss {boot(k, base, L)}'), flush=True)
