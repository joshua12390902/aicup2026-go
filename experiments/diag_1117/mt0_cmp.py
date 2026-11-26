"""Arm M of PLAN 2026-11-17 18:02: the multi-task set family (QLOSS=mt0 MT_DROP=0) on the m12r channel as a third family.
  python -I experiments/diag_1117/mt0_cmp.py
Pooled over the three single-colour evaluations (D2 s0k0, D1 s0k0, D2 s1k1), bootstrap over players; EQ = sizes 5/10/15/20 weighted equally (the decision
metric), micro for information. Forms: base d1q (GBM .5 + set .5) -> GBM .5 + set .25 + mt0 .25 (pre-registered); also at w_set .6 (GBM .4 + set .6 ->
GBM .4 + set .3 + mt0 .3) and mt0 alone against set. Each family = mean of its 1..n and 5/10/15/20 versions."""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
O = 'data_proc/exp/qbig'; E1 = np.exp(-1); D = []
fam = lambda n, t, suf: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
for tp, seed, K in (('D2', 0, 0), ('D1', 0, 0), ('D2', 1, 1)):
    suf = f'k{K}_q{seed}esR{tp}'; q = np.load(f'{O}/q_{suf}.npz'); y = q['qy']; qn = q['qn']
    G = fam('gbm', f'{tp}xoid_m12r', suf); S = fam('set', f'{tp}xoid_m12r', suf); M = fam('set', f'{tp}xoid_m12rmt0', suf)
    assert np.allclose(G, fam('gbm', f'{tp}xoid_m12rmt0', suf)), 'the GBM caches of the two arms differ'
    we = np.zeros(len(y))
    for n in (5, 10, 15, 20): m = qn == n; we[m] = 1. / m.sum()
    D.append(dict(y=y, qp=q['qp'], we=we, wm=np.full(len(y), 1. / len(y)), F={'base': .5 * G + .5 * S, 'mt0': .5 * G + .25 * S + .25 * M, 'base6': .4 * G + .6 * S, 'mt06': .4 * G + .3 * S + .3 * M, 'setonly': S, 'mt0only': M}))
def sc(P, y): d = np.abs(decide(P) - y); return np.where(d == 0, 1., np.where(d == 1, E1, 0.))
ll = lambda P, y: -np.log(P[np.arange(len(y)), y] + 1e-12)
for d in D: d['ix'] = {p: np.flatnonzero(d['qp'] == p) for p in np.unique(d['qp'])}
players = np.unique(np.concatenate([d['qp'] for d in D])); rg = np.random.default_rng(0); BS = [rg.choice(players, len(players)) for _ in range(500)]
def stat(v, w, ps=None):
    out = []
    for d, vv, ww in zip(D, v, w):
        ii = np.arange(len(d['y'])) if ps is None else np.concatenate([d['ix'][p] for p in ps if p in d['ix']]); out.append(np.average(vv[ii], weights=ww[ii]))
    return np.mean(out)
ci = lambda f, pt: f'{pt:+.4f} [{np.percentile(f, 2.5):+.4f}, {np.percentile(f, 97.5):+.4f}]'
print('arm M (mt0 family on m12r): pooled over 3 evaluations')
for new, old in (('mt0', 'base'), ('mt06', 'base6'), ('mt0only', 'setonly')):
    dS = [sc(d['F'][new], d['y']) - sc(d['F'][old], d['y']) for d in D]; dL = [ll(d['F'][new], d['y']) - ll(d['F'][old], d['y']) for d in D]; we = [d['we'] for d in D]; wm = [d['wm'] for d in D]
    print(f'  {new:8s} - {old:8s}: EQ {ci([stat(dS, we, ps) for ps in BS], stat(dS, we))}  micro {ci([stat(dS, wm, ps) for ps in BS], stat(dS, wm))}  logloss(EQ) {ci([stat(dL, we, ps) for ps in BS], stat(dL, we))}', flush=True)
