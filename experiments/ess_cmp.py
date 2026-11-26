"""2026-11-11 single-colour TRAINING questions on the D2 tables (E19): d1qm form with mixed-colour training (production recipe) against the same
form with single-colour training questions, on the single-colour evaluation questions of D2. Metric eq = sizes 5/10/15/20 weighted equally
(as the test). Discovery: pipeline 0 / question seed 0; pre-registered confirmation (PLAN 2026-11-11 05:32): pipeline 1 / question seed 1.
Pre-registered form S-mix: every family = (mixed-colour training + single-colour training) / 2.
  python experiments/ess_cmp.py"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; D = {}
FORMS = ('d1qm form, mixed-colour training', 'S-mix: every family (mixed + single) / 2', 'all three single-colour', 'GBM + set single, mt0 mixed', 'mt0 alone mixed', 'mt0 alone (mixed + single) / 2', 'GBM alone mixed', 'GBM alone single')
for name, K, sd in (('discovery (pipeline 0, question seed 0)', 0, 0), ('confirmation (pipeline 1, question seed 1)', 1, 1)):
    f = lambda n, t, s: f'{O}/{n}_{t}k{K}_q{sd}{s}RD2.npy'; need = [f(n, t, s) for n in ('gbm', 'gbmN') for t in ('D2',) for s in ('es', 'esS')] + [f(n, t, s) for n in ('set', 'setN') for t in ('D2', 'D2mt0') for s in ('es', 'esS')]
    if not all(os.path.exists(x) for x in need): print(f'{name}: caches missing, skipped'); continue
    q = np.load(f'{O}/q_k{K}_q{sd}esRD2.npz'); q2 = np.load(f'{O}/q_k{K}_q{sd}esSRD2.npz'); assert (q['qy'] == q2['qy']).all() and (q['qp'] == q2['qp']).all() and (q['qn'] == q2['qn']).all(); qy, qp, qn = q['qy'], q['qp'], q['qn']
    L = lambda n, t, s: (np.load(f(n, t, s)) + np.load(f(n + 'N', t, s))) / 2; G, S, M, Gs, Ss, Ms = L('gbm', 'D2', 'es'), L('set', 'D2', 'es'), L('set', 'D2mt0', 'es'), L('gbm', 'D2', 'esS'), L('set', 'D2', 'esS'), L('set', 'D2mt0', 'esS')
    R = dict(zip(FORMS, (.5 * G + .25 * S + .25 * M, .25 * (G + Gs) + .125 * (S + Ss) + .125 * (M + Ms), .5 * Gs + .25 * Ss + .25 * Ms, .5 * Gs + .25 * Ss + .25 * M, M, (M + Ms) / 2, G, Gs)))
    w = np.zeros(len(qy))
    for n in (5, 10, 15, 20): w[qn == n] = 1 / (qn == n).sum() / 4
    D[name] = dict(qp=qp, qn=qn, w=w, sc={k: scores(decide(v), qy) for k, v in R.items()}, idx={p: np.flatnonzero(qp == p) for p in np.unique(qp)})
players = np.unique(np.concatenate([d['qp'] for d in D.values()])); r = np.random.default_rng(0); BS = [r.choice(players, len(players)) for _ in range(1000)]
def stat(d, a, c, ps=None):
    ii = np.arange(len(d['qp'])) if ps is None else np.concatenate([d['idx'][p] for p in ps if p in d['idx']]); x = d['sc'][a][ii] - d['sc'][c][ii]; return (x * d['w'][ii]).sum() / d['w'][ii].sum()
ci = lambda o: f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'; ref = FORMS[0]
for name, d in D.items():
    print(f'== {name}: {len(d["qp"])} single-colour questions, sizes {[int((d["qn"] == n).sum()) for n in (5, 10, 15, 20)]}')
    for k in FORMS: print(f'  {k:42s} eq {(d["sc"][k] * d["w"]).sum() / d["w"].sum():.4f} micro {d["sc"][k].mean():.4f} | ' + ' '.join(f'n{n} {d["sc"][k][d["qn"] == n].mean():.3f}' for n in (5, 10, 15, 20)) + ('' if k == ref else f' | vs d1qm form: eq {ci([stat(d, k, ref, ps) for ps in BS])}'), flush=True)
if len(D) == 2:
    print('== both evaluations (mean of the eq differences, joint bootstrap over players)')
    for k in FORMS[1:4]: print(f'  {k:42s} {ci([np.mean([stat(d, k, ref, ps) for d in D.values()]) for ps in BS])}')
