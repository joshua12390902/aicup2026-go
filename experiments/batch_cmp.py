"""2026-11-11 batch comparison on the C3 harness caches (mode e, 15,648 questions): soft-target question GBMs (SDG, caches gbm*_g50),
soft-target multi-task set models (SDM, set*_mt0sdm50), self-distilled set models (sd50) and the role-swap evidence channel (E17, caches
*_sw*). Every form is compared with the d1qm form (GBM .5 + set .25 + mt0 .25) by a paired bootstrap over players; the second column
re-weights the questions so that every size 5/10/15/20 has the natural class mix (test players come from the un-thinned population, PLAN
2026-11-11) and weighs the four sizes equally.
  python experiments/batch_cmp.py"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; q = np.load(f'{O}/q_k0_q0e.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']
def fam(n, t=''):
    a, b = f'{O}/{n}_{t}k0_q0e.npy', f'{O}/{n}N_{t}k0_q0e.npy'; return (np.load(a) + np.load(b)) / 2 if os.path.exists(a) and os.path.exists(b) else None
G, S, M = fam('gbm'), fam('set'), fam('set', 'mt0'); X = dict(Gg=fam('gbm', 'g50'), Ms=fam('set', 'mt0sdm50'), Sd=fam('set', 'sd50'), Gw=fam('gbm', 'sw'), Sw=fam('set', 'sw'), Mw=fam('set', 'swmt0'), Gwg=fam('gbm', 'swg50'), Mws=fam('set', 'swmt0sdm50'))
print('caches present:', [k for k, v in X.items() if v is not None])
R = {'d1qm form: GBM .5 + set .25 + mt0 .25': .5 * G + .25 * S + .25 * M, 'families alone: GBM': G, 'set': S, 'mt0': M}
def add(name, f):
    try:
        v = f()
        if v is not None: R[name] = v
    except TypeError: pass
add('GBM-sd alone', lambda: X['Gg']); add('mt0-sd alone', lambda: X['Ms']); add('GBM-swap alone', lambda: X['Gw']); add('set-swap alone', lambda: X['Sw']); add('mt0-swap alone', lambda: X['Mw'])
add('GBM-sd .5 + set .25 + mt0 .25', lambda: .5 * X['Gg'] + .25 * S + .25 * M); add('GBM .5 + set .25 + mt0-sd .25', lambda: .5 * G + .25 * S + .25 * X['Ms']); add('GBM .5 + set-sd .25 + mt0 .25', lambda: .5 * G + .25 * X['Sd'] + .25 * M)
add('all three soft: GBM-sd .5 + set-sd .25 + mt0-sd .25', lambda: .5 * X['Gg'] + .25 * X['Sd'] + .25 * X['Ms']); add('GBM-sd .5 + mt0-sd .5', lambda: .5 * X['Gg'] + .5 * X['Ms']); add('GBM-sd .4 + set-sd .2 + mt0-sd .4', lambda: .4 * X['Gg'] + .2 * X['Sd'] + .4 * X['Ms'])
add('swap: GBM-sw .5 + set-sw .5', lambda: .5 * X['Gw'] + .5 * X['Sw']); add('swap added: (GBM + GBM-sw) .25 each + (set + set-sw) .125 each + mt0 .25', lambda: .25 * G + .25 * X['Gw'] + .125 * S + .125 * X['Sw'] + .25 * M)
add('swap replaces: GBM-sw .5 + set-sw .25 + mt0 .25', lambda: .5 * X['Gw'] + .25 * X['Sw'] + .25 * M); add('swap all: GBM-sw .5 + set-sw .25 + mt0-sw .25', lambda: .5 * X['Gw'] + .25 * X['Sw'] + .25 * X['Mw'])
add('swap + soft: GBM-sw-sd .5 + set-sw .25 + mt0-sw-sd .25', lambda: .5 * X['Gwg'] + .25 * X['Sw'] + .25 * X['Mws'])
nat = np.bincount(qy[np.unique(qp, return_index=True)[1]], minlength=10); nat = nat / nat.sum(); sizes = (5, 10, 15, 20); w = np.zeros(len(qy))
for n in sizes: m = qn == n; sh = np.bincount(qy[m], minlength=10) / m.sum(); w[m] = (nat / sh)[qy[m]] / m.sum() / 4
Sc = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, c, Z, wt=None):
    o = [(Z[a][ii] - Z[c][ii]).mean() if wt is None else ((Z[a][ii] - Z[c][ii]) * wt[ii]).sum() / wt[ii].sum() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
ref = list(R)[0]; wm = lambda s: (s * w).sum() / w.sum()
print(f'{len(qy)} questions, {len(pp)} players; "nat" = natural class mix at every size, sizes weighted equally')
for k in R:
    print(f'{k:70s} micro {Sc[k].mean():.4f} nat {wm(Sc[k]):.4f} logloss {L[k].mean():.4f} | n5 {Sc[k][qn == 5].mean():.3f} n10 {Sc[k][qn == 10].mean():.3f} n15 {Sc[k][qn == 15].mean():.3f} n20 {Sc[k][qn == 20].mean():.3f}' + ('' if k == ref else f' | vs d1qm: {boot(k, ref, Sc)} nat {boot(k, ref, Sc, w)} logloss {boot(k, ref, L)}'), flush=True)
