"""Question model on the game-averaged RAW per-game features (the 349 stacker inputs), instead of on the per-game model's evidence:
a per-game model weighs a feature by its single-game signal-to-noise; a feature that is noisy within a player but consistent between
players is worth more after averaging over the games of a question than the per-game evidence gives it credit for.
Arms (question GBM, same folds / evaluation questions as experiments/qset.py): production qfeat v2 (cached), raw means only,
qfeat v2 + raw means; and their means with each other and with the set model.   python experiments/qraw.py SEED"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays
from qfeat import arrays, question
from agg_compare import scores, macro
seed = int(sys.argv[1]); OLD = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']; tabs = OLD + [f'data_proc/kata_gamesC{i}.pkl' for i in (1, 2, 3)]; cv, ch = 'runs/cv_ABC3d0_v5', 'runs/cv_ABC3o0'
z0 = np.load('runs/cv_ABa0_v5/oof.npz'); y0, player0, key0, fold0 = z0['label'].astype(int), z0['player'], z0['key'].astype(int), z0['fold']
by0 = {int(p): g.values for p, g in pd.Series(np.arange(len(y0))).groupby(player0)}; rng = np.random.default_rng(seed); Q = []
for p, ii in by0.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
qy = np.array([y0[i[0]] for _, i in Q]); qf = np.array([fold0[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); qk = [key0[i] for _, i in Q]
def ev_of(c):
    z = np.load(c + '/oof.npz'); M = json.load(open(c + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); return z, np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']]), M
z, ev, M = ev_of(cv); zc, evo, _ = ev_of(ch); key = z['key'].astype(int); assert (zc['key'] == z['key']).all(); y, player, fold = z['label'].astype(int), z['player'], z['fold']
T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T); A = arrays(T, z['probs']); pos = pd.Series(np.arange(len(key)), index=key)
cols = [c for c in M['features'] if not c.startswith('cnn')]; RAW = T[cols].values.astype(np.float32); print(f'{len(key)} games, {len(cols)} raw features (CNN logits left out: model outputs, in-sample for the CNN training players)', flush=True)
def raw(ii):
    x = RAW[ii]; m = np.nanmean(x, 0) if len(ii) > 1 else x[0]; s = np.nanstd(x, 0) if len(ii) > 1 else np.zeros(x.shape[1], np.float32); return np.concatenate([m, s, [len(ii)]])
import warnings; warnings.filterwarnings('ignore')
QI = [pos.loc[k].values for k in qk]; by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; r = np.random.default_rng(seed + 1000); TR = []
for p, ii in by.items():
    for _ in range(6): TR.append((p, r.choice(ii, int(r.integers(1, len(ii) + 1)), replace=False)))
Ty = np.array([y[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); pls = np.unique(Tp)
f2 = lambda ii: question(ev, G, ii, evo, A, True); F2 = np.stack([f2(i) for _, i in TR]); Q2 = np.stack([f2(i) for i in QI]); FR = np.stack([raw(i) for _, i in TR]); QR = np.stack([raw(i) for i in QI]); print('features built', F2.shape, FR.shape, flush=True)
def gbm(F, QF, ff=.8):
    pg = np.zeros((len(Q), NUM_CLASSES))
    for fd in range(5):
        m = qf == fd
        for s in range(5):
            inner = np.random.default_rng(100 * fd + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != fd) & ~isin; b = (Tf != fd) & isin
            bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=ff, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[a], Ty[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[m] += bst.predict(QF[m]) / 5
    return pg
R = {'qfeat v2 (production)': np.load(f'data_proc/exp/qprob3/new_q{seed}.npy')}; R['raw means'] = gbm(FR, QR, .3); print('raw done', flush=True); R['qfeat + raw means'] = gbm(np.concatenate([F2, FR], 1), np.concatenate([Q2, QR], 1), .3)
for k in ('raw means', 'qfeat + raw means'): np.save(f'data_proc/exp/qprob3/{k.replace(" ", "").replace("+", "_")}_new_q{seed}.npy', R[k])
R['mean: qfeat, raw'] = (R['qfeat v2 (production)'] + R['raw means']) / 2; R['mean: qfeat, qfeat+raw'] = (R['qfeat v2 (production)'] + R['qfeat + raw means']) / 2
sp = f'data_proc/exp/qprob3/qs_new_q{seed}.npy'
if os.path.exists(sp): S_ = np.load(sp); R['mean: qfeat, set'] = (R['qfeat v2 (production)'] + S_) / 2; R['mean: qfeat, set, raw'] = (R['qfeat v2 (production)'] + S_ + R['raw means']) / 3; R['mean: qfeat, set, qfeat+raw'] = (R['qfeat v2 (production)'] + S_ + R['qfeat + raw means']) / 3
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(2000)]
def boot(a, b, X):
    o = [X[a][ii].mean() - X[b][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
base = 'qfeat v2 (production)'
for k in R: print(f'{k:28s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} | n<=7 {S[k][qn <= 7].mean():.3f} n 8-11 {S[k][(qn > 7) & (qn <= 11)].mean():.3f} n>=12 {S[k][qn >= 12].mean():.3f}' + ('' if k == base else f' | - production: score {boot(k, base, S)} logloss {boot(k, base, L)}'), flush=True)
