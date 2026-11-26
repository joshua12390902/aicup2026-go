"""Single-colour (test-like) check of the mt0 third set family: caches of qset_big.py mode "es" with REF D2 on the D2 pipeline
(data_proc/exp/qbig/*_D2k0_q0esRD2.npy and *_D2mt0k0_q0esRD2.npy; review follow-up of 2026-11-08). Forms: production (GBM .5 + set .5),
d1qm (GBM .5 + [set .5 + mt0 set .5] .5), mt0 only as set family, and GBM/set weight variants. Paired bootstrap by player (1000 draws), per size.
  python experiments/es_mt0_cmp.py [SUF=esRD2] [TAG=D2]"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from common import decide
from agg_compare import scores
SUF = sys.argv[1] if len(sys.argv) > 1 else 'esRD2'; TAG = sys.argv[2] if len(sys.argv) > 2 else 'D2'; O = 'data_proc/exp/qbig'
q = np.load(f'{O}/q_k0_q0{SUF}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']
ld = lambda n, t: np.load(f'{O}/{n}_{t}k0_q0{SUF}.npy')
g = (ld('gbm', TAG) + ld('gbmN', TAG)) / 2; s = (ld('set', TAG) + ld('setN', TAG)) / 2; m = (ld('set', TAG + 'mt0') + ld('setN', TAG + 'mt0')) / 2
gm = (ld('gbm', TAG + 'mt0') + ld('gbmN', TAG + 'mt0')) / 2; print('GBM caches of the mt0 run identical to the base run:', np.allclose(g, gm))
R = {'GBM family': g, 'set family (production)': s, 'mt0 set family': m, 'set+mt0 half-half': (s + m) / 2,
     'production: GBM .5 + set .5': .5 * g + .5 * s,
     'd1qm form: GBM .5 + (set+mt0)/2 .5': .5 * g + .5 * (s + m) / 2,
     'GBM .5 + mt0 .5': .5 * g + .5 * m,
     'GBM .4 + (set+mt0)/2 .6': .4 * g + .6 * (s + m) / 2,
     'GBM .6 + (set+mt0)/2 .4': .6 * g + .4 * (s + m) / 2,
     'GBM .5 + (set .25 + mt0 .75) .5': .5 * g + .5 * (.25 * s + .75 * m)}
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, c, Z, mask=None):
    if mask is None: o = [Z[a][ii].mean() - Z[c][ii].mean() for ii in B]
    else: o = [(Z[a][ii][mask[ii]].mean() - Z[c][ii][mask[ii]].mean()) for ii in B]
    return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
base = 'production: GBM .5 + set .5'
print(f'{len(qy)} single-colour questions ({SUF}), {len(pp)} players, sizes {np.bincount(qn, minlength=21)[[5, 10, 15, 20]].tolist()} of 5/10/15/20 (truncated questions counted at their size), mean {qn.mean():.1f}; differences against the production form')
for k in R: print(f'{k:38s} micro {S[k].mean():.4f} logloss {L[k].mean():.4f} | n5 {S[k][qn == 5].mean():.3f} n10 {S[k][qn == 10].mean():.3f} n15 {S[k][qn == 15].mean():.3f} n20 {S[k][qn == 20].mean():.3f}' + ('' if k == base else f' | score {boot(k, base, S)} logloss {boot(k, base, L)}'), flush=True)
k = 'd1qm form: GBM .5 + (set+mt0)/2 .5'; print('d1qm form vs production by size:', ' '.join(f'n{n} {boot(k, base, S, qn == n)}' for n in (5, 10, 15, 20)))
print('answers changed d1qm form vs production:', f'{(decide(R[k]) != decide(R[base])).mean():.4f}')
# equal weight per size, as the test (100 questions per size)
w = np.zeros(len(qn)); 
for n in (5, 10, 15, 20): w[qn == n] = 0.25 / (qn == n).sum()
print('test-size-weighted (25%% per size) micro: production %.4f, d1qm form %.4f, GBM .5 + mt0 .5 %.4f' % tuple((S[x] * w).sum() for x in (base, k, 'GBM .5 + mt0 .5')))
