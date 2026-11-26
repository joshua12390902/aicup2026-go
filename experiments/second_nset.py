"""Second level trained on test-like question sizes (5/10/15/20 games) versus the current uniform 1..20, and the average of both (both). Questions scored: sizes drawn from
{5,10,15,20} (clipped to the player's games), same players as pair_cv/blend_cv (>= 9 games). 10 pipelines (random 5 + fixed 5), probabilities averaged.
  python experiments/second_nset.py SEED"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool
from agg_compare import scores, macro
seed = int(sys.argv[1]); TF = 'data_proc/kata_gamesF.pkl'
ARMS = [(f'runs/cv_AB{s}_v5', None) for s in ['', 'r1', 'r2', 'r3', 'r4']] + [(f'runs/cv_ABf{s}_v5', TF) for s in ['', 'r1', 'r2', 'r3', 'r4']]
TABS = ['data_proc/kata_gamesAx.pkl', 'data_proc/kata_gamesB_valx.pkl', 'data_proc/kata_gamesB_trx.pkl']
z0 = np.load(ARMS[0][0] + '/oof.npz'); y, player, fold, key = z0['label'].astype(int), z0['player'], z0['fold'], z0['key']; N = np.arange(len(y))
Ga = pool_arrays(pd.concat([pd.read_pickle(t) for t in TABS]).drop_duplicates('key').set_index('key').loc[key].reset_index()); Gb = pool_arrays(pd.read_pickle(TF).set_index('key').loc[key].reset_index())
by = {int(p): g.values for p, g in pd.Series(N).groupby(player)}; rng = np.random.default_rng(seed); Q = []
for p, ii in by.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = min(int(rng.choice([5, 10, 15, 20])), len(ii)); Q.append((p, rng.choice(ii, n, replace=False)))
def training_questions(kind):
    r = np.random.default_rng(seed + 100); T = []
    for p, ii in by.items():
        for _ in range(6):
            n = int(r.integers(1, len(ii) + 1)) if kind == 'uniform' else min(int(r.choice([5, 10, 15, 20])), len(ii)); T.append((p, r.choice(ii, n, replace=False)))
    return T
qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); print(len(Q), 'questions, sizes', {int(k): int(v) for k, v in zip(*np.unique(qn, return_counts=True))}, flush=True)
def run(kind):
    TR = training_questions(kind); Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); pls = np.unique(Tp); out = []
    for ai, (cv, tab) in enumerate(ARMS):
        z = np.load(cv + '/oof.npz'); M = json.load(open(cv + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); ev = np.log(z['probs'] + 1e-9) - np.log(pri[fold]); G = Gb if tab else Ga
        F = np.stack([lr_features_pool(ev[i], G, i) for _, i in TR]); QF = np.stack([lr_features_pool(ev[i], G, i) for _, i in Q]); pg = np.zeros((5, len(Q), NUM_CLASSES))
        for f in range(5):
            m = qf == f
            for s in range(5):
                inner = np.random.default_rng(100 * f + s + 1 + 10 * ai).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a_ = (Tf != f) & ~isin; b_ = (Tf != f) & isin
                bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[a_], Ty[a_]), 2000, valid_sets=[lgb.Dataset(F[b_], Ty[b_])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[s, m] = bst.predict(QF[m])
        out.append(pg.mean(0)); print(f'  {kind}: arm {ai + 1}/10 done', flush=True)
    return np.mean(out, 0)
R = {k: run(k) for k in ['uniform', 'testlike']}; R['both'] = (R['uniform'] + R['testlike']) / 2; S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(2000)]
for k in R: print(f'{k:9s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} | ' + ' '.join(f'n{n} {S[k][qn == n].mean():.3f}' for n in (5, 10, 15, 20)), flush=True)
for a, b in [('testlike', 'uniform'), ('both', 'uniform'), ('both', 'testlike')]:
    o = [S[a][ii].mean() - S[b][ii].mean() for ii in B]; l = [L[a][ii].mean() - L[b][ii].mean() for ii in B]
    print(f'{a} - {b}: score {np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]  logloss {np.mean(l):+.4f} [{np.percentile(l, 2.5):+.4f}, {np.percentile(l, 97.5):+.4f}]', flush=True)
