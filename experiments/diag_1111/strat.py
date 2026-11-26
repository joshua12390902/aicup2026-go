"""Where does the offline gain of the mt0 family come from? Paired differences of the three scored blend forms by stratum (win record of the question) and size."""
import os, sys, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import harness_q as H
from common import decide
from agg_compare import scores
D = H.load('C3'); T = D['T']; Q = D['Q']; qy = D['qy']; qn = D['qn']; qp = D['qp']
wr = np.nan_to_num(T['g_final_wr_target'].values.astype(float)); win = wr > .5
wf = np.array([win[ii].mean() for _, ii in Q])
g, s, m = H.fam('gbm'), H.fam('set'), H.fam('set', 'mt0')
F = {'d1q (gbm.5 set.5)': .5 * g + .5 * s, 'd1qm (gbm.5 set.25 mt0.25)': .5 * g + .25 * s + .25 * m, 'm75 (gbm.25 mt0.75)': .25 * g + .75 * m, 'gbm': g, 'set': s, 'mt0': m}
S = {k: scores(decide(v), qy) for k, v in F.items()}
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(500)]
def ci(d, sel):
    o = [d[ii][sel[ii]].mean() for ii in B]; return f'{d[sel].mean():+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
strata = {'all wins': wf == 1, 'all losses': wf == 0, 'win share >= .8 (not all)': (wf >= .8) & (wf < 1), 'win share .2-.8': (wf > .2) & (wf < .8), 'win share <= .2 (not 0)': (wf <= .2) & (wf > 0), 'everything': wf >= 0}
base = 'd1q (gbm.5 set.5)'
for nm, sel in strata.items():
    print(f'\n== {nm}: {sel.sum()} questions ({sel.mean():.3f}); by size ' + ' '.join(f'n{k}:{(sel & (qn == k)).sum()}' for k in (5, 10, 15, 20)))
    print('   level: ' + '  '.join(f'{k.split()[0]} {S[k][sel].mean():.4f}' for k in F))
    for k in ('d1qm (gbm.5 set.25 mt0.25)', 'm75 (gbm.25 mt0.75)'):
        print(f'   {k.split()[0]:5s} - d1q: {ci(S[k] - S[base], sel)}   | n5 {ci(S[k] - S[base], sel & (qn == 5))}  n20 {ci(S[k] - S[base], sel & (qn == 20))}')
