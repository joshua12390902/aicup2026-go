"""2026-11-18 (R6): paired harness comparison of two channel arms in the forms of the final blend.
  python -I experiments/diag_1118/r5form_cmp.py NEW_XTAG OLD_XTAG          e.g. oid_mLr oid_m12r
Pooled over the three single-colour evaluations (D2 s0k0, D1 s0k0, D2 s1k1), bootstrap over players (500 resamples); EQ = sizes 5/10/15/20 weighted equally (the
decision metric), micro for information. Each family = mean of its 1..n and 5/10/15/20 versions (caches of experiments/qset_big.py: gbm / gbmN / set / setN of
<XTAG>, multi-task set family set / setN of <XTAG>mt0). Forms: R5 = GBM .4 + set .3 + multi-task .3 (the decision form; needs the mt0 caches of both arms),
d1q = GBM .5 + set .5, and every family alone. Also the R5-form difference per evaluation and per question size."""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
NEW, OLD = sys.argv[1], sys.argv[2]; O = 'data_proc/exp/qbig'; E1 = np.exp(-1); D = []; EV = (('D2', 0, 0), ('D1', 0, 0), ('D2', 1, 1))
fam = lambda n, t, suf: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
MT = all(os.path.exists(f'{O}/set_{tp}x{a}mt0k{K}_q{seed}esR{tp}.npy') for tp, seed, K in EV for a in (NEW, OLD))
for tp, seed, K in EV:
    suf = f'k{K}_q{seed}esR{tp}'; q = np.load(f'{O}/q_{suf}.npz'); y = q['qy']; qn = q['qn']; F = {}
    for a in (NEW, OLD):
        G = fam('gbm', f'{tp}x{a}', suf); S = fam('set', f'{tp}x{a}', suf); F[a, 'gbm'] = G; F[a, 'set'] = S; F[a, 'd1q'] = .5 * G + .5 * S
        if MT: M = fam('set', f'{tp}x{a}mt0', suf); assert np.allclose(G, fam('gbm', f'{tp}x{a}mt0', suf)), 'the GBM caches of the mt0 arm differ'; F[a, 'mt'] = M; F[a, 'R5'] = .4 * G + .3 * S + .3 * M
    we = np.zeros(len(y))
    for n in (5, 10, 15, 20): m = qn == n; we[m] = 1. / m.sum()
    D.append(dict(name=f'{tp} s{seed}k{K}', y=y, qp=q['qp'], qn=qn, we=we, wm=np.full(len(y), 1. / len(y)), F=F))
def sc(P, y): d = np.abs(decide(P) - y); return np.where(d == 0, 1., np.where(d == 1, E1, 0.))
ll = lambda P, y: -np.log(P[np.arange(len(y)), y] + 1e-12)
for d in D: d['ix'] = {p: np.flatnonzero(d['qp'] == p) for p in np.unique(d['qp'])}
players = np.unique(np.concatenate([d['qp'] for d in D])); rg = np.random.default_rng(0); BS = [rg.choice(players, len(players)) for _ in range(500)]
def stat(v, w, ps=None, sub=None):
    out = []
    for i, (d, vv, ww) in enumerate(zip(D, v, w)):
        if sub is not None and i != sub: continue
        ii = np.arange(len(d['y'])) if ps is None else np.concatenate([d['ix'][p] for p in ps if p in d['ix']]); out.append(np.average(vv[ii], weights=ww[ii]))
    return np.mean(out)
ci = lambda f, pt: f'{pt:+.4f} [{np.percentile(f, 2.5):+.4f}, {np.percentile(f, 97.5):+.4f}]'
we = [d['we'] for d in D]; wm = [d['wm'] for d in D]; print(f'{NEW} - {OLD}: pooled over 3 evaluations ({sum(len(d["y"]) for d in D)} questions; EQ = sizes 5/10/15/20, equal weight)' + ('' if MT else ' | NO mt0 caches for both arms: R5 form skipped'))
for f in (['R5'] if MT else []) + ['d1q', 'gbm', 'set'] + (['mt'] if MT else []):
    S = [sc(d['F'][NEW, f], d['y']) for d in D]; S0 = [sc(d['F'][OLD, f], d['y']) for d in D]; dS = [a - b for a, b in zip(S, S0)]; dL = [ll(d['F'][NEW, f], d['y']) - ll(d['F'][OLD, f], d['y']) for d in D]
    print(f'  {f:4s}: EQ score {stat(S0, we):.4f} -> {stat(S, we):.4f}  diff {ci([stat(dS, we, ps) for ps in BS], stat(dS, we))}  micro {ci([stat(dS, wm, ps) for ps in BS], stat(dS, wm))}  logloss(EQ) {ci([stat(dL, we, ps) for ps in BS], stat(dL, we))}', flush=True)
    if f == ('R5' if MT else 'd1q'):
        for i, d in enumerate(D): print(f'        {d["name"]}: EQ {ci([stat(dS, we, ps, i) for ps in BS], stat(dS, we, sub=i))}  logloss(EQ) {stat(dL, we, sub=i):+.4f}')
        print('        by size: ' + '  '.join(f'{n}: {np.mean([dS[i][d["qn"] == n].mean() for i, d in enumerate(D)]):+.4f}' for n in (5, 10, 15, 20)))
