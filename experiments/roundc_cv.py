"""Round C (every player brought to 20 KataGo-analysed games) inside the pipeline: stackers trained on A+B+C (runs/cv_ABCa{0..4}_v5 with v5
all-moves logits = c, runs/cv_ABCa{0..4}_v6 with v6 logits = d) against the old all-moves ones (cv_ABa{0..4}_v5 = a, cv_ABa{0..4}_v6 = v),
paired on the questions of blend_cv.py (old games only, so the numbers are comparable with earlier PLAN entries; the benefit of real 15/20-game
training questions is not visible here). Question models of the new arms are trained on questions drawn from all their games (up to 20 per player).
With SEED 0 also prints the single-game comparison on the old games.
  python experiments/roundc_cv.py SEED"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool
from agg_compare import scores, macro
seed = int(sys.argv[1]); CACHE = 'data_proc/exp/qprob'; os.makedirs(CACHE, exist_ok=True)
OLD = ['data_proc/kata_gamesAx.pkl', 'data_proc/kata_gamesB_valx.pkl', 'data_proc/kata_gamesB_trx.pkl']
NEW = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl', 'data_proc/kata_gamesC1.pkl', 'data_proc/kata_gamesC2.pkl', 'data_proc/kata_gamesC3.pkl']
ARMS = {}
for k in range(5):
    ARMS[f'a{k}'] = (f'runs/cv_ABa{k}_v5', OLD, 10 * k); ARMS[f'v{k}'] = (f'runs/cv_ABa{k}_v6', OLD, 10 * k)
    ARMS[f'c{k}'] = (f'runs/cv_ABCa{k}_v5', NEW, 10 * k); ARMS[f'd{k}'] = (f'runs/cv_ABCa{k}_v6', NEW, 10 * k)
ARMS = {k: v for k, v in ARMS.items() if os.path.exists(v[0] + '/oof.npz')}
A5, V5, C5, D5 = ['+'.join(f'{c}{k}' for k in range(5)) for c in 'avcd']
BLENDS = [b for b in [A5, V5, C5, D5, A5 + '+' + V5, C5 + '+' + D5] if all(k in ARMS for k in b.split('+'))]
z0 = np.load('runs/cv_ABa0_v5/oof.npz'); y0, player0, key0, fold0 = z0['label'].astype(int), z0['player'], z0['key'].astype(int), z0['fold']
by0 = {int(p): g.values for p, g in pd.Series(np.arange(len(y0))).groupby(player0)}; rng = np.random.default_rng(seed); Q = []
for p, ii in by0.items():  # the same draws as blend_cv.py -> the same questions
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
qy = np.array([y0[i[0]] for _, i in Q]); qf = np.array([fold0[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); qk = [key0[i] for _, i in Q]
def gbm(F, Ty, Tp, Tf, QF, off):
    pls = np.unique(Tp); pg = np.zeros((5, len(Q), NUM_CLASSES))
    for f in range(5):
        m = qf == f
        for s in range(5):
            inner = np.random.default_rng(100 * f + s + 1 + off).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != f) & ~isin; b = (Tf != f) & isin
            bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1 + off), lgb.Dataset(F[a], Ty[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[s, m] = bst.predict(QF[m])
    return pg.mean(0)
def load(name):
    cv, tabs, off = ARMS[name]; z = np.load(cv + '/oof.npz'); M = json.load(open(cv + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)])
    return z['key'].astype(int), z['probs'], np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']]), z['fold'], z['player'], z['label'].astype(int), tabs, off
def arm(name):
    f = f'{CACHE}/{name}_q{seed}.npy'
    if os.path.exists(f): return np.load(f)
    key, P, ev, fold, player, y, tabs, off = load(name); G = pool_arrays(pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index())
    pos = pd.Series(np.arange(len(key)), index=key); QF = np.stack([lr_features_pool(ev[pos.loc[k].values], G, pos.loc[k].values) for k in qk])
    by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; r = np.random.default_rng(seed + 1000 + off); TR = []
    for p, ii in by.items():
        for _ in range(6):
            n = int(r.integers(1, len(ii) + 1)); TR.append((p, r.choice(ii, n, replace=False)))
    F = np.stack([lr_features_pool(ev[i], G, i) for _, i in TR]); Ty = np.array([y[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); Tf = np.array([fold[i[0]] for _, i in TR])
    print(f'  {name}: {len(key)} games, training questions up to {max(len(i) for _, i in TR)} games', flush=True); R = gbm(F, Ty, Tp, Tf, QF, off); np.save(f, R); return R
def boot(idx, keys, a, b, it=2000):
    r = np.random.default_rng(0); o = []
    for _ in range(it):
        ii = np.concatenate([idx[p] for p in r.choice(keys, len(keys))]); o.append(a[ii].mean() - b[ii].mean())
    return f'{np.mean(o):+.4f} [{np.percentile(o,2.5):+.4f}, {np.percentile(o,97.5):+.4f}]'
if seed == 0:
    pp0 = np.unique(player0); ia = {p: by0[int(p)] for p in pp0}; N0 = np.arange(len(y0))
    for new, old in [('c0', 'a0'), ('d0', 'v0')]:
        if new not in ARMS or old not in ARMS: continue
        kn, Pn = load(new)[:2]; ko, Po = load(old)[:2]; Pn = Pn[pd.Series(np.arange(len(kn)), index=kn).loc[key0].values]; Po = Po[pd.Series(np.arange(len(ko)), index=ko).loc[key0].values]
        cn, co = (Pn.argmax(1) == y0).astype(float), (Po.argmax(1) == y0).astype(float); ln, lo = -np.log(Pn[N0, y0] + 1e-9), -np.log(Po[N0, y0] + 1e-9)
        print(f'single game {old} -> {new}: acc {co.mean():.4f} -> {cn.mean():.4f} ({boot(ia, pp0, cn, co)})  logloss {lo.mean():.4f} -> {ln.mean():.4f} ({boot(ia, pp0, ln, lo)})', flush=True)
R = {k: arm(k) for k in ARMS}
for b in BLENDS: R[b] = np.mean([R[k] for k in b.split('+')], 0)
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}
for k, v in R.items():
    d = '' if k == 'a0' else f'  - a0: score {boot(idx, pp, S[k], S["a0"])}  logloss {boot(idx, pp, L[k], L["a0"])}'
    print(f'{k:24s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} exact {(decide(v) == qy).mean():.3f}{d}', flush=True)
for a, b in [(C5, A5), (D5, V5), (C5, V5), (C5 + '+' + D5, A5 + '+' + V5), (C5 + '+' + D5, C5), (D5, C5)]:
    if a in R and b in R: print(f'{a} - {b}: score {boot(idx, pp, S[a], S[b])}  logloss {boot(idx, pp, L[a], L[b])}', flush=True)
