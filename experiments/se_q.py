"""Does the SE network add information beyond the current stacker? Same questions as agg_q2 (seed), question-level LightGBM (5 models averaged, fold-crossed over players)
with and without question-level SE statistics.  python experiments/se_q.py <cv dir> <seed> <se dir[,se dir]> [table ...]"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool
from agg_compare import scores, macro
from se_features import load_shards, add_se
cv, seed, se_dirs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','); tabs = sys.argv[4:] or ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']
z = np.load(f'{cv}/oof.npz'); M = json.load(open(f'{cv}/meta.json')); P, y, player, fold, key = z['probs'], z['label'].astype(int), z['player'], z['fold'], z['key']
pri = np.array([M['fold_priors'][str(f)] for f in range(5)]); ev = np.log(P + 1e-9) - np.log(pri[fold])
T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key]; G = pool_arrays(T); T = T.reset_index()
for i, d in enumerate(se_dirs): T = add_se(T, load_shards(d), prefix=f'se{i}' if len(se_dirs) > 1 else '')
secols = [c for c in T.columns if c.startswith('se')]; print(len(secols), 'se columns; missing frac', round(float(T[secols[0]].isna().mean()), 4), flush=True)
SA = T[secols].values.astype(np.float32); w = np.maximum(T['n_moves'].values / 2.0, 1.0)
print('single-game corr with label:', {c: round(float(np.corrcoef(np.nan_to_num(T[c].values), y)[0, 1]), 3) for c in secols if c.endswith(('t_mean', 'o_mean', 't_q50', 'd_mean', 't_end', 't_lp'))}, flush=True)
print('reference corr: t_postmean_exp_rank', round(float(np.corrcoef(np.nan_to_num(T['t_postmean_exp_rank'].values.astype(float)), y)[0, 1]), 3), flush=True)
def se_q(ii):
    x = SA[ii]; ww = w[ii][:, None]; m = np.nansum(x * ww, 0) / ww.sum(); s = np.nanstd(x, 0) if len(ii) > 1 else np.zeros(x.shape[1]); return np.concatenate([m, s])
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; rng = np.random.default_rng(seed); Q = []; TR = []
for p, ii in by.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
for p, ii in by.items():
    for _ in range(6):
        n = int(rng.integers(1, len(ii) + 1)); TR.append((p, rng.choice(ii, n, replace=False)))
Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q])
Fb = np.stack([lr_features_pool(ev[i], G, i) for _, i in TR]); Qb = np.stack([lr_features_pool(ev[i], G, i) for _, i in Q]); Fs = np.stack([se_q(i) for _, i in TR]); Qs = np.stack([se_q(i) for _, i in Q])
pls = np.unique(Tp)
def gbm(F, QF):
    pg = np.zeros((5, len(Q), NUM_CLASSES))
    for f in range(5):
        m = qf == f
        for s in range(5):
            inner = np.random.default_rng(100 * f + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); A = (Tf != f) & ~isin; B = (Tf != f) & isin
            b = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[A], Ty[A]), 2000, valid_sets=[lgb.Dataset(F[B], Ty[B])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[s, m] = b.predict(QF[m])
    return pg.mean(0)
R = {'base': gbm(Fb, Qb), 'base+SE q': gbm(np.c_[Fb, Fs], np.c_[Qb, Qs]), 'SE q only': gbm(np.c_[Fs, Fb[:, 30]], np.c_[Qs, Qb[:, 30]])}
S = {k: scores(decide(v), qy) for k, v in R.items()}
for k, s in S.items(): print(f'{k:12s} micro {s.mean():.4f} macro {macro(s, qy):.4f} logloss {-np.log(R[k][np.arange(len(qy)), qy] + 1e-9).mean():.4f} | n5-8 {s[qn<=8].mean():.3f} n9-12 {s[(qn>=9)&(qn<=12)].mean():.3f} n13+ {s[qn>=13].mean():.3f}')
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; bb = np.random.default_rng(0); o = []
for _ in range(2000):
    ii = np.concatenate([idx[p] for p in bb.choice(pp, len(pp))]); o.append(S['base+SE q'][ii].mean() - S['base'][ii].mean())
print(f'base+SE q - base: {np.mean(o):+.4f} [{np.percentile(o,2.5):+.4f}, {np.percentile(o,97.5):+.4f}]')
