"""Which blend for the final file? Three kinds of pipelines with the production question features (src/qfeat.py version 2), on the questions
of blend_cv.py: old random-symmetry (A+B: runs/cv_ABa0_v5 + cv_ABo0), new random-symmetry (A+B+C3: runs/cv_ABC3d0_v5 + cv_ABC3o0), old
fixed-symmetry (table F: runs/cv_ABf_v5 + cv_ABfo0; a second KataGo extraction of the same games, so averaging it also averages feature
noise). Question probabilities cached in data_proc/exp/qprob3.   python experiments/blend3_cv.py SEED"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays
from qfeat import arrays, question
from agg_compare import scores, macro
seed = int(sys.argv[1]); CACHE = 'data_proc/exp/qprob3'; os.makedirs(CACHE, exist_ok=True)
OLD = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']; NEW = OLD + [f'data_proc/kata_gamesC{i}.pkl' for i in (1, 2, 3)]
ARMS = {'old': ('runs/cv_ABa0_v5', 'runs/cv_ABo0', OLD), 'new': ('runs/cv_ABC3d0_v5', 'runs/cv_ABC3o0', NEW), 'fixed': ('runs/cv_ABf_v5', 'runs/cv_ABfo0', ['data_proc/kata_gamesF.pkl']),
        'new1': ('runs/cv_ABC3d1_v5', 'runs/cv_ABC3o1', NEW), 'c1': ('runs/cv_ABC1d0_v5', 'runs/cv_ABC1o0', OLD + ['data_proc/kata_gamesC1.pkl'])}
z0 = np.load('runs/cv_ABa0_v5/oof.npz'); y0, player0, key0, fold0 = z0['label'].astype(int), z0['player'], z0['key'].astype(int), z0['fold']
by0 = {int(p): g.values for p, g in pd.Series(np.arange(len(y0))).groupby(player0)}; rng = np.random.default_rng(seed); Q = []
for p, ii in by0.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
qy = np.array([y0[i[0]] for _, i in Q]); qf = np.array([fold0[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); qk = [key0[i] for _, i in Q]
def ev_of(cv):
    z = np.load(cv + '/oof.npz'); M = json.load(open(cv + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); return z, np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']])
def arm(name):
    fc = f'{CACHE}/{name}_q{seed}.npy'
    if os.path.exists(fc): return np.load(fc)
    cv, ch, tabs = ARMS[name]; z, ev = ev_of(cv); zc, evo = ev_of(ch); key = z['key'].astype(int); assert (zc['key'] == z['key']).all(); y, player, fold = z['label'].astype(int), z['player'], z['fold']
    T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T); A = arrays(T, z['probs']); pos = pd.Series(np.arange(len(key)), index=key)
    f = lambda ii: question(ev, G, ii, evo, A, True); QF = np.stack([f(pos.loc[k].values) for k in qk]); by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; r = np.random.default_rng(seed + 1000); TR = []
    for p, ii in by.items():
        for _ in range(6): TR.append((p, r.choice(ii, int(r.integers(1, len(ii) + 1)), replace=False)))
    F = np.stack([f(i) for _, i in TR]); Ty = np.array([y[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); pls = np.unique(Tp); pg = np.zeros((len(Q), NUM_CLASSES))
    for fd in range(5):
        m = qf == fd
        for s in range(5):
            inner = np.random.default_rng(100 * fd + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != fd) & ~isin; b = (Tf != fd) & isin
            bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=4, seed=s + 1), lgb.Dataset(F[a], Ty[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[m] += bst.predict(QF[m]) / 5
    np.save(fc, pg); print('  done', name, flush=True); return pg
R = {k: arm(k) for k in ARMS}; W = {'old+fixed (yesterday 0.7240)': dict(old=1, fixed=1), 'old+fixed+new (submission_c3)': dict(old=1, fixed=1, new=1), 'new only': dict(new=1), 'new+new1': dict(new=1, new1=1), 'new+fixed': dict(new=1, fixed=1), '2 new+fixed': dict(new=1, new1=1, fixed=1), '3 new+fixed': dict(new=1.5, new1=1.5, fixed=1), 'new+new1+c1+fixed': dict(new=1, new1=1, c1=1, fixed=1), 'new+new1+old+fixed': dict(new=1, new1=1, old=1, fixed=1)}
B_ = {k: sum(w * R[a] for a, w in ws.items()) / sum(ws.values()) for k, ws in W.items()}
S = {k: scores(decide(v), qy) for k, v in B_.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in B_.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(2000)]
def boot(a, b, X):
    o = [X[a][ii].mean() - X[b][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
base = 'old+fixed+new (submission_c3)'
for k in B_: print(f'{k:32s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} | n<=7 {S[k][qn <= 7].mean():.3f} n 8-11 {S[k][(qn > 7) & (qn <= 11)].mean():.3f} n>=12 {S[k][qn >= 12].mean():.3f}' + ('' if k == base else f' | - c3 blend: score {boot(k, base, S)} logloss {boot(k, base, L)}'), flush=True)
