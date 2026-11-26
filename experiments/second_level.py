"""Question-level model variants on the same simulated questions, paired against the current GBM5 (multiclass).  python experiments/second_level.py SEED [cvdir]
Arms: ordinal decomposition (9 binary y>k models), stronger regularisation, more training questions per player, training questions restricted to n>=3 (test has n>=5)."""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool
from agg_compare import scores, macro
seed = int(sys.argv[1]); cv = sys.argv[2] if len(sys.argv) > 2 else 'runs/cv_AB_v5'; TABS = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']
z = np.load(f'{cv}/oof.npz'); M = json.load(open(f'{cv}/meta.json')); y, player, fold, key = z['label'].astype(int), z['player'], z['fold'], z['key']
pri = np.array([M['fold_priors'][str(f)] for f in range(5)]); ev = np.log(z['probs'] + 1e-9) - np.log(pri[fold])
T = pd.concat([pd.read_pickle(t) for t in TABS]).drop_duplicates('key').set_index('key').loc[key]; G = pool_arrays(T)
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; rng = np.random.default_rng(seed); Q = []; TR = []
for p, ii in by.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
for p, ii in by.items():
    for _ in range(6):
        n = int(rng.integers(1, len(ii) + 1)); TR.append((p, rng.choice(ii, n, replace=False)))
r3 = np.random.default_rng(seed + 50); MORE = []
for p, ii in by.items():
    for _ in range(14):
        n = int(r3.integers(1, len(ii) + 1)); MORE.append((p, r3.choice(ii, n, replace=False)))
fn = lambda ii: lr_features_pool(ev[ii], G, ii)
qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); QF = np.stack([fn(i) for _, i in Q])
def arrays(L): return np.stack([fn(i) for _, i in L]), np.array([y[i[0]] for _, i in L]), np.array([fold[i[0]] for _, i in L]), np.array([p for p, _ in L]), np.array([len(i) for _, i in L])
F, Ty, Tf, Tp, Tn = arrays(TR); F2, Ty2, Tf2, Tp2, Tn2 = arrays(TR + MORE); print(len(TR), len(TR + MORE), 'training questions', flush=True); pls = np.unique(Tp)
BASE = dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6)
def split(Pl, Fo, f, s, extra=None):
    inner = np.random.default_rng(100 * f + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Pl, inner); m = Fo != f
    if extra is not None: m = m & extra
    return m & ~isin, m & isin
def multi(FF, YY, FO, PL, params=BASE, keep=None, rounds=2000, stop=100):
    pg = np.zeros((5, len(Q), NUM_CLASSES))
    for f in range(5):
        m = qf == f
        for s in range(5):
            A, B = split(PL, FO, f, s, keep); b = lgb.train(dict(params, seed=s + 1), lgb.Dataset(FF[A], YY[A]), rounds, valid_sets=[lgb.Dataset(FF[B], YY[B])], callbacks=[lgb.early_stopping(stop, verbose=False)]); pg[s, m] = b.predict(QF[m])
    return pg.mean(0)
def ordinal(FF, YY, FO, PL):
    pg = np.zeros((5, len(Q), NUM_CLASSES)); pr = dict(BASE, objective='binary'); pr.pop('num_class')
    for f in range(5):
        m = qf == f
        for s in range(5):
            A, B = split(PL, FO, f, s); G_ = np.zeros((m.sum(), NUM_CLASSES - 1))
            for k in range(NUM_CLASSES - 1):
                b = lgb.train(dict(pr, seed=s + 1), lgb.Dataset(FF[A], (YY[A] > k).astype(int)), 1000, valid_sets=[lgb.Dataset(FF[B], (YY[B] > k).astype(int))], callbacks=[lgb.early_stopping(60, verbose=False)]); G_[:, k] = b.predict(QF[m])
            G_ = np.minimum.accumulate(G_, 1); P_ = np.zeros((m.sum(), NUM_CLASSES)); P_[:, 0] = 1 - G_[:, 0]; P_[:, 1:-1] = G_[:, :-1] - G_[:, 1:]; P_[:, -1] = G_[:, -1]; pg[s, m] = np.maximum(P_, 1e-6)
    p = pg.mean(0); return p / p.sum(1, keepdims=True)
R = {}
R['base'] = multi(F, Ty, Tf, Tp); print('base done', flush=True)
R['more_q(20/player)'] = multi(F2, Ty2, Tf2, Tp2); print('more done', flush=True)
R['n>=3 only'] = multi(F, Ty, Tf, Tp, keep=Tn >= 3); print('n3 done', flush=True)
R['strong_reg'] = multi(F, Ty, Tf, Tp, dict(BASE, learning_rate=.02, num_leaves=7, min_data_in_leaf=200, feature_fraction=.5, lambda_l2=10.), rounds=4000, stop=200); print('reg done', flush=True)
R['ordinal'] = ordinal(F, Ty, Tf, Tp); print('ordinal done', flush=True)
R['ordinal+base'] = (R['ordinal'] + R['base']) / 2
S = {k: scores(decide(v), qy) for k, v in R.items()}; LL = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}
for k, s in S.items(): print(f'{k:20s} micro {s.mean():.4f} macro {macro(s, qy):.4f} logloss {LL[k].mean():.4f} exact {(decide(R[k])==qy).mean():.3f} | n5-8 {s[qn<=8].mean():.3f} n9-12 {s[(qn>=9)&(qn<=12)].mean():.3f} n13+ {s[qn>=13].mean():.3f}')
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; bb = np.random.default_rng(0)
for k in list(R)[1:]:
    o = []
    for _ in range(2000):
        ii = np.concatenate([idx[p] for p in bb.choice(pp, len(pp))]); o.append(S[k][ii].mean() - S['base'][ii].mean())
    print(f'{k} - base: {np.mean(o):+.4f} [{np.percentile(o,2.5):+.4f}, {np.percentile(o,97.5):+.4f}]', flush=True)
