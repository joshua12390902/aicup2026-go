"""Paired comparison of stackers on identical simulated questions (5-20 games, players with >= 9 games, as agg_q2) with the question-level GBM (5 models, fold-crossed over players).
  python experiments/pair_cv.py SEED name=cvdir[+se[:sedir]][+qx][+tab=table.pkl] ...     first arm is the reference of the paired bootstrap
+se  adds move-weighted question means and between-game std of the SE columns to the second level
+qx  adds the same statistics of the extra per-game features listed in QX (needs the *x tables)"""
import sys, json, os, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool
from agg_compare import scores, macro
from se_features import load_shards, add_se
seed = int(sys.argv[1]); arms = [a.split('=', 1) for a in sys.argv[2:]]
TABS = ['data_proc/kata_gamesAx.pkl', 'data_proc/kata_gamesB_valx.pkl', 'data_proc/kata_gamesB_trx.pkl']
QX = ['x_mle', 'x_mle_cl', 'x_mle_w', 'x_mle_hiH', 'x_mle_loH', 'x_lhd_hiH', 'x_lhd_loH', 'y_mle', 'y_mle_hiH', 'y_lhd_hiH', 'xopen_mle', 'xmid_mle', 'xend_mle', 'x_ll_med', 'x_ll_p100', 'x_ll_reg', 'x_ll_undec', 'x_wl_logit', 'x_ll_gt5', 'x_ll_gt10', 'x_pun_top3', 'x_pun_ll', 'x_sur_main', 'x_local', 'x_tenuki_late', 'x_line2', 'x_streak3', 'd_mle', 'e_lead_t']
z0 = np.load(arms[0][1].split('+')[0] + '/oof.npz'); y, player, fold, key = z0['label'].astype(int), z0['player'], z0['fold'], z0['key']
T = pd.concat([pd.read_pickle(t) for t in TABS]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T); w = np.maximum(T['n_moves'].values / 2.0, 1.0)
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; rng = np.random.default_rng(seed); Q = []; TR = []
for p, ii in by.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
for p, ii in by.items():
    for _ in range(6):
        n = int(rng.integers(1, len(ii) + 1)); TR.append((p, rng.choice(ii, n, replace=False)))
Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); pls = np.unique(Tp)
def stats(SA, ii):
    x = SA[ii]; ww = w[ii][:, None]; ok = np.isfinite(x); m = np.nansum(x * ww, 0) / np.maximum((ok * ww).sum(0), 1e-9); s = np.nanstd(x, 0) if len(ii) > 1 else np.zeros(x.shape[1]); return np.concatenate([m, s])
def gbm(F, QF):
    pg = np.zeros((5, len(Q), NUM_CLASSES))
    for f in range(5):
        m = qf == f
        for s in range(5):
            inner = np.random.default_rng(100 * f + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); A = (Tf != f) & ~isin; B = (Tf != f) & isin
            b = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[A], Ty[A]), 2000, valid_sets=[lgb.Dataset(F[B], Ty[B])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[s, m] = b.predict(QF[m])
    return pg.mean(0)
R = {}
for name, spec in arms:
    parts = spec.split('+'); cv = parts[0]; z = np.load(f'{cv}/oof.npz'); M = json.load(open(f'{cv}/meta.json')); assert (z['key'] == key).all() and (z['fold'] == fold).all(), cv
    pri = np.array([M['fold_priors'][str(f)] for f in range(5)]); ev = np.log(z['probs'] + 1e-9) - np.log(pri[fold]); extra = []
    Gq = G
    for o in parts[1:]:
        if o.startswith('tab='): Gq = pool_arrays(pd.read_pickle(o[4:]).set_index('key').loc[key])  # question-level humanSL pool from this arm's own table
    for o in parts[1:]:
        if o.startswith('se'):
            d = o.split(':', 1)[1] if ':' in o else 'data_proc/se_infty'; Ts = add_se(T[['key', 'color', 'hd']].copy(), load_shards(d)); cols = [c for c in Ts.columns if c.startswith('se_')]; print(name, len(cols), 'se columns, missing', round(float(Ts[cols[0]].isna().mean()), 4), flush=True); extra.append(Ts[cols].values.astype(np.float32))
        if o == 'qx': extra.append(T[QX].values.astype(np.float32))
    SA = np.concatenate(extra, 1) if extra else None
    fn = (lambda ii: np.concatenate([lr_features_pool(ev[ii], Gq, ii), stats(SA, ii)])) if SA is not None else (lambda ii: lr_features_pool(ev[ii], Gq, ii))
    R[name] = gbm(np.stack([fn(i) for _, i in TR]), np.stack([fn(i) for _, i in Q])); s = scores(decide(R[name]), qy)
    print(f'{name:18s} micro {s.mean():.4f} macro {macro(s, qy):.4f} logloss {-np.log(R[name][np.arange(len(qy)), qy] + 1e-9).mean():.4f} exact {(decide(R[name])==qy).mean():.3f} | n5-8 {s[qn<=8].mean():.3f} n9-12 {s[(qn>=9)&(qn<=12)].mean():.3f} n13+ {s[qn>=13].mean():.3f}', flush=True)
S = {k: scores(decide(v), qy) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; bb = np.random.default_rng(0); base = arms[0][0]; LL = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}
for k in list(R)[1:]:
    o = []; l = []
    for _ in range(2000):
        ii = np.concatenate([idx[p] for p in bb.choice(pp, len(pp))]); o.append(S[k][ii].mean() - S[base][ii].mean()); l.append(LL[k][ii].mean() - LL[base][ii].mean())
    print(f'{k} - {base}: score {np.mean(o):+.4f} [{np.percentile(o,2.5):+.4f}, {np.percentile(o,97.5):+.4f}]  logloss {np.mean(l):+.4f} [{np.percentile(l,2.5):+.4f}, {np.percentile(l,97.5):+.4f}]', flush=True)
