"""Question-GBM hyper-parameter arms (PLAN 2026-11-18): GBM family of arm oid_m12r<TAG> against the production GBM family (oid_m12r) on the same questions.
  python -I experiments/diag_1118/gbm_hp_cmp.py EVALS TAG [TAG2 ...]      EVALS e.g. D2:0:0 or D2:0:0,D1:0:0,D2:1:1
EQ = sizes 5/10/15/20 only, equal weight per size (the decision metric); bootstrap over players. Forms: GBM family alone; R5 form GBM .4 + set .3 + multi-task .3."""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
O = 'data_proc/exp/qbig'; E1 = np.exp(-1); EV = [(a.split(':')[0], int(a.split(':')[1]), int(a.split(':')[2])) for a in sys.argv[1].split(',')]; TAGS = sys.argv[2:]
fam = lambda n, t, suf: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
def sc(P, y): d = np.abs(decide(P) - y); return np.where(d == 0, 1., np.where(d == 1, E1, 0.))
ll = lambda P, y: -np.log(P[np.arange(len(y)), y] + 1e-12)
ci = lambda f, pt: f'{pt:+.4f} [{np.percentile(f, 2.5):+.4f}, {np.percentile(f, 97.5):+.4f}]'
for tag in TAGS:
    D = []
    for tp, seed, K in EV:
        suf = f'k{K}_q{seed}esR{tp}'; q = np.load(f'{O}/q_{suf}.npz'); y = q['qy']; qn = q['qn']; we = np.zeros(len(y))
        for n in (5, 10, 15, 20): m = qn == n; we[m] = 1. / m.sum()
        G0 = fam('gbm', f'{tp}xoid_m12r', suf); G1 = fam('gbm', f'{tp}xoid_m12r{tag}', suf); S = fam('set', f'{tp}xoid_m12r', suf); M = fam('set', f'{tp}xoid_m12rmt0', suf)
        assert np.array_equal(S, fam('set', f'{tp}xoid_m12r{tag}', suf)), 'the set caches of the arm are not the copies of the m12r arm'
        D.append(dict(y=y, qp=q['qp'], we=we, ix={p: np.flatnonzero(q['qp'] == p) for p in np.unique(q['qp'])}, F={'g0': G0, 'g1': G1, 'r0': .4 * G0 + .3 * S + .3 * M, 'r1': .4 * G1 + .3 * S + .3 * M}))
    players = np.unique(np.concatenate([d['qp'] for d in D])); rg = np.random.default_rng(0); BS = [rg.choice(players, len(players)) for _ in range(500)]
    def stat(v, ps=None):
        out = []
        for d, vv in zip(D, v):
            ii = np.arange(len(d['y'])) if ps is None else np.concatenate([d['ix'][p] for p in ps if p in d['ix']]); out.append((vv[ii] * d['we'][ii]).sum() / d['we'][ii].sum())
        return np.mean(out)
    for new, old, nm in (('g1', 'g0', 'GBM family alone'), ('r1', 'r0', 'R5 form')):
        dS = [sc(d['F'][new], d['y']) - sc(d['F'][old], d['y']) for d in D]; dL = [ll(d['F'][new], d['y']) - ll(d['F'][old], d['y']) for d in D]
        print(f'{tag:4s} {nm:17s}: EQ score {ci([stat(dS, ps) for ps in BS], stat(dS))}  logloss(EQ) {ci([stat(dL, ps) for ps in BS], stat(dL))}  per evaluation {" ".join(f"{(v * d["we"]).sum() / d["we"].sum():+.4f}" for v, d in zip(dS, D))}', flush=True)
