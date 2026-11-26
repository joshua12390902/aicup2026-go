"""2026-11-11: blend weights under the test-like metric. Two harness caches: C3 pipeline 0 mode e (mixed colours, 15,648 questions) and
D2 mode es (single colour, 15,330 questions). Metric "nat": questions of size 5/10/15/20 only, re-weighted so that every size has the
natural class mix of the players (the test players come from the un-thinned population: size is independent of the class) and the four
sizes weigh the same. Forms GBM a + set b + mt0 c against the d1qm form (.5/.25/.25), paired bootstrap over players.
  python experiments/natmix_weights.py"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'
def run(name, qf, g, s, m):
    q = np.load(qf); qy, qp, qn = q['qy'], q['qp'], q['qn']; ld = lambda a: (np.load(f'{O}/{a[0]}') + np.load(f'{O}/{a[1]}')) / 2; G, S, M = ld(g), ld(s), ld(m)
    nat = np.bincount(qy[np.unique(qp, return_index=True)[1]], minlength=10); nat = nat / nat.sum(); w = np.zeros(len(qy))
    for n in (5, 10, 15, 20): k = qn == n; sh = np.bincount(qy[k], minlength=10) / k.sum(); w[k] = (nat / sh)[qy[k]] / k.sum() / 4
    forms = {'d1qm .50/.25/.25': (.5, .25, .25), 'production .50/.50/0': (.5, .5, 0), '.50/.125/.375': (.5, .125, .375), '.50/0/.50': (.5, 0, .5), '.40/.20/.40': (.4, .2, .4), '.40/.10/.50': (.4, .1, .5), '.33/.17/.50': (1 / 3, 1 / 6, .5), '.30/0/.70': (.3, 0, .7), '.25/.25/.50': (.25, .25, .5), '.20/0/.80': (.2, 0, .8), '0/0/1 (mt0 alone)': (0, 0, 1)}
    Sc = {k: scores(decide(a * G + b * S + c * M), qy) for k, (a, b, c) in forms.items()}
    pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
    def boot(a, c, wt=None):
        o = [(Sc[a][ii] - Sc[c][ii]).mean() if wt is None else ((Sc[a][ii] - Sc[c][ii]) * wt[ii]).sum() / wt[ii].sum() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
    print(f'== {name}: {len(qy)} questions; GBM / set / mt0 weights'); ref = 'd1qm .50/.25/.25'
    for k in forms: print(f'  {k:22s} micro {Sc[k].mean():.4f} nat {(Sc[k] * w).sum() / w.sum():.4f} | ' + ' '.join(f'n{n} {(Sc[k] * w)[qn == n].sum() / w[qn == n].sum():.3f}' for n in (5, 10, 15, 20)) + ('' if k == ref else f' | vs d1qm: micro {boot(k, ref)} nat {boot(k, ref, w)}'), flush=True)
run('C3 pipeline 0, mode e (mixed colours)', f'{O}/q_k0_q0e.npz', ('gbm_k0_q0e.npy', 'gbmN_k0_q0e.npy'), ('set_k0_q0e.npy', 'setN_k0_q0e.npy'), ('set_mt0k0_q0e.npy', 'setN_mt0k0_q0e.npy'))
run('D2, mode es (single colour)', f'{O}/q_k0_q0esRD2.npz', ('gbm_D2k0_q0esRD2.npy', 'gbmN_D2k0_q0esRD2.npy'), ('set_D2k0_q0esRD2.npy', 'setN_D2k0_q0esRD2.npy'), ('set_D2mt0k0_q0esRD2.npy', 'setN_D2mt0k0_q0esRD2.npy'))
