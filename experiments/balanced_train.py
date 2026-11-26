"""If the test set is class-balanced (the training set has exactly 100,000 games per class; the test has exactly 100 questions per size),
the target is the class-averaged score (macro), and our question models are trained on the player distribution (A 20%, 1D 5%).
Question GBM of one stacker (runs/cv_ABa0_v5) trained (N) on 6 questions per player, (B) on the same number of questions per class,
(W) on N with class weights 1/frequency; decisions with the model's own prior, and for N also with the prior divided out.
Same evaluation questions as blend_cv.py; micro and macro, bootstrap over players on the macro difference.  python experiments/balanced_train.py SEED"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool
from agg_compare import scores
seed = int(sys.argv[1]); cv = 'runs/cv_ABa0_v5'; TABS = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']
z = np.load(cv + '/oof.npz'); y, player, fold, key = z['label'].astype(int), z['player'], z['fold'], z['key']; M = json.load(open(cv + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)])
ev = np.log(z['probs'] + 1e-9) - np.log(pri[fold]); G = pool_arrays(pd.concat([pd.read_pickle(t) for t in TABS]).drop_duplicates('key').set_index('key').loc[key].reset_index())
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; rng = np.random.default_rng(seed); Q = []
for p, ii in by.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
feat = lambda S: np.stack([lr_features_pool(ev[i], G, i) for _, i in S]); QF = feat(Q); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q])
pl_y = {p: y[ii[0]] for p, ii in by.items()}; cls = [[p for p in by if pl_y[p] == c] for c in range(NUM_CLASSES)]; pnat = np.array([len(c) for c in cls]) / len(by)
def questions(kind):
    r = np.random.default_rng(seed + 100); S = []
    if kind == 'B':
        per = 6 * len(by) // NUM_CLASSES
        for c in range(NUM_CLASSES):
            for p in r.choice(cls[c], per): ii = by[p]; S.append((p, r.choice(ii, int(r.integers(1, len(ii) + 1)), replace=False)))
    else:
        for p, ii in by.items():
            for _ in range(6): S.append((p, r.choice(ii, int(r.integers(1, len(ii) + 1)), replace=False)))
    return S
def fit(TR, weighted):
    F = feat(TR); Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); pls = np.unique(Tp); out = np.zeros((len(Q), NUM_CLASSES)); w = (1 / pnat)[Ty] if weighted else np.ones(len(Ty)); w = w / w.mean()
    for f in range(5):
        m = qf == f
        for s in range(5):
            inner = np.random.default_rng(100 * f + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != f) & ~isin; b = (Tf != f) & isin
            bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[a], Ty[a], weight=w[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b], weight=w[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); out[m] += bst.predict(QF[m]) / 5
    return out
PN = fit(questions('N'), False); print('  N done', flush=True); PB = fit(questions('B'), False); print('  B done', flush=True); PW = fit(questions('N'), True); print('  W done', flush=True)
div = lambda P: (P / pnat) / (P / pnat).sum(1, keepdims=True); mul = lambda P: (P * pnat) / (P * pnat).sum(1, keepdims=True)
R = {'N natural prior (deployed)': PN, 'N prior divided out': div(PN), 'B balanced questions': PB, 'B x natural prior': mul(PB), 'W class weights': PW, 'W x natural prior': mul(PW), 'N+B mean, uniform': (div(PN) + PB) / 2}
S = {k: scores(decide(v), qy) for k, v in R.items()}; cw = (1 / (np.bincount(qy, minlength=NUM_CLASSES) / len(qy)))[qy]; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(2000)]
mac = lambda s, ii: np.average(s[ii], weights=cw[ii])
def boot(a, b, fn):
    o = [fn(S[a], ii) - fn(S[b], ii) for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
base = 'N natural prior (deployed)'; allq = np.arange(len(qy))
for k in R: print(f'{k:28s} micro {S[k].mean():.4f}  macro {mac(S[k], allq):.4f}' + ('' if k == base else f'   - deployed: macro {boot(k, base, mac)}  micro {boot(k, base, lambda s, ii: s[ii].mean())}') + '   per class ' + ' '.join(f'{S[k][qy == c].mean():.2f}' for c in range(NUM_CLASSES)), flush=True)
