"""Final blend with the question-level set models (experiments/qset.py --arm ...): per pipeline the question GBM (cache of blend3_cv.py)
and the set model, on the questions of blend_cv.py. Base: the production blend new + new1 + c1 + fixed with GBMs only (submission_c3w/c3x).
  python experiments/blend4_cv.py SEED [set-model name suffix]"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd
from common import decide
from agg_compare import scores, macro
seed = int(sys.argv[1]); NM = sys.argv[2] if len(sys.argv) > 2 else ''; C = 'data_proc/exp/qprob3'
z0 = np.load('runs/cv_ABa0_v5/oof.npz'); y0, player0 = z0['label'].astype(int), z0['player']
by0 = {int(p): g.values for p, g in pd.Series(np.arange(len(y0))).groupby(player0)}; rng = np.random.default_rng(seed); Q = []
for p, ii in by0.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
qy = np.array([y0[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q])
arms = ['new', 'new1', 'c1', 'fixed']; Gb = {k: np.load(f'{C}/{k}_q{seed}.npy') for k in arms}; St = {k: np.load(f'{C}/qs{NM}_{k}_q{seed}.npy') for k in arms if os.path.exists(f'{C}/qs{NM}_{k}_q{seed}.npy')}; print('set models for', list(St))
mean = lambda d, ks: np.mean([d[k] for k in ks], 0); ks = [k for k in arms if k in St]; g = mean(Gb, arms); B_ = {'GBM: new+new1+c1+fixed (production)': g}
if 'new' in St: B_['new: GBM'] = Gb['new']; B_['new: set model'] = St['new']; B_['new: mean of both'] = (Gb['new'] + St['new']) / 2
if ks:
    s = mean(St, ks); B_[f'set models only ({"+".join(ks)})'] = s
    for w in (.25, .33, .5, .67): B_[f'production GBMs x {1 - w:.2f} + set models x {w:.2f}'] = (1 - w) * g + w * s
S = {k: scores(decide(v), qy) for k, v in B_.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in B_.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(2000)]
def boot(a, b, X):
    o = [X[a][ii].mean() - X[b][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
base = 'GBM: new+new1+c1+fixed (production)'
for k in B_: print(f'{k:42s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} | n<=7 {S[k][qn <= 7].mean():.3f} n 8-11 {S[k][(qn > 7) & (qn <= 11)].mean():.3f} n>=12 {S[k][qn >= 12].mean():.3f}' + ('' if k == base else f' | - production: score {boot(k, base, S)} logloss {boot(k, base, L)}'), flush=True)
