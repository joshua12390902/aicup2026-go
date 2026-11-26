"""Question-level features that target the persistent player offset (experiments/offset_analysis.py): pooled win rate (final winrate of the
target), the human-SL rank estimate of the target's moves and of the opponents' moves and their gap, their spread over the games, game
length, loss differences target - opponent, colour, handicap size. Added to the question GBM of one stacker (runs/cv_ABa0_v5) and compared
on the questions of blend_cv.py, same models and seeds; sets are cumulative so the gain can be attributed.
  python experiments/qfeat.py SEED"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool
from agg_compare import scores, macro
seed = int(sys.argv[1]); cv = sys.argv[2] if len(sys.argv) > 2 else 'runs/cv_ABa0_v5'; TABS = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']
z = np.load(cv + '/oof.npz'); y, player, fold, key = z['label'].astype(int), z['player'], z['fold'], z['key']; M = json.load(open(cv + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)])
ev = np.log(z['probs'] + 1e-9) - np.log(pri[fold]); T = pd.concat([pd.read_pickle(t) for t in TABS]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T)
c = lambda k: np.nan_to_num(T[k].values.astype(float)); WR, TP, OP, NM, DLL, DLP, OLL, COL, HD, HS = c('g_final_wr_target'), c('t_postmean_exp_rank'), c('o_postmean_exp_rank'), c('n_moves'), c('d_ll_mean'), c('d_lp_mean'), c('o_ll_mean'), c('color'), c('hd'), c('hd_signed')
EX = (z['probs'] * np.arange(NUM_CLASSES)).sum(1); sd = lambda x: x.std() if len(x) > 1 else 0.0
def extra(ii, base):
    wr, t, o = WR[ii], TP[ii], OP[ii]; n0 = len(base) - 8  # pooled() ends with mle_t, mle_o, LL, BIG, hds, hd2p, hd1, logW
    win = [wr.mean(), (wr > .5).mean(), (wr > .9).mean(), (wr < .1).mean()]
    so = [t.mean(), o.mean(), (t - o).mean(), base[n0] - base[n0 + 1], sd(t), sd(o), sd(t - o)]
    oth = [NM[ii].mean(), sd(NM[ii]), DLL[ii].mean(), DLP[ii].mean(), OLL[ii].mean(), COL[ii].mean(), np.abs(HS[ii]).mean(), EX[ii].mean(), sd(EX[ii])]
    hdo = HD[ii] >= 2; eq = ~hdo  # the opponents' estimate shifted by the handicap, and the even games alone
    hx = [(o + HS[ii] * 1.0).mean(), o[eq].mean() if eq.any() else o.mean(), t[eq].mean() if eq.any() else t.mean(), wr[eq].mean() if eq.any() else wr.mean()]
    return win, so, oth, hx
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; rng = np.random.default_rng(seed); Q = []; TR = []
for p, ii in by.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
for p, ii in by.items():
    for _ in range(6):
        n = int(rng.integers(1, len(ii) + 1)); TR.append((p, rng.choice(ii, n, replace=False)))
def feats(S):
    B, W, SO, OT, HX = [], [], [], [], []
    for _, i in S:
        b = lr_features_pool(ev[i], G, i); w, so, ot, hx = extra(i, b); B.append(b); W.append(w); SO.append(so); OT.append(ot); HX.append(hx)
    return [np.asarray(a, float) for a in (B, W, SO, OT, HX)]
FT = feats(TR); FQ = feats(Q); Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); pls = np.unique(Tp)
def gbm(F, QF):
    pg = np.zeros((5, len(Q), NUM_CLASSES))
    for f in range(5):
        m = qf == f
        for s in range(5):
            inner = np.random.default_rng(100 * f + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != f) & ~isin; b = (Tf != f) & isin
            bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[a], Ty[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[s, m] = bst.predict(QF[m])
    return pg.mean(0)
SETS = {'base': [0], '+win': [0, 1], '+win+side': [0, 1, 2], '+win+side+other': [0, 1, 2, 3], '+all': [0, 1, 2, 3, 4], '+side': [0, 2]}; R = {}
for k, ix in SETS.items(): R[k] = gbm(np.hstack([FT[j] for j in ix]), np.hstack([FQ[j] for j in ix])); print(f'  {k} done ({sum(FT[j].shape[1] for j in ix)} features)', flush=True)
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(2000)]
def boot(a, b, X):
    o = [X[a][ii].mean() - X[b][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
for k in R: print(f'{k:18s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} exact {(decide(R[k]) == qy).mean():.3f}' + ('' if k == 'base' else f'  - base: score {boot(k, "base", S)}  logloss {boot(k, "base", L)}'), flush=True)
np.save(f'data_proc/exp/qfeat_all_q{seed}.npy', R['+all'])
