"""2026-11-11 pre-registered confirmation of the blend form F* = GBM .25 + mt0 .75 against the d1qm form (GBM .5 + set .25 + mt0 .25);
PLAN 2026-11-11 04:25 / 04:28, metric corrected 04:32 (eq). Metric "nat": per evaluation, the question sizes 5/10/15/20 with >= 200 questions, each re-weighted to the
natural class mix of the players, sizes weighted equally. Confirmation evaluations R1-R4 (no mt0 cache existed before the registration);
the two discovery evaluations are printed for reference only. Pooled statistic = mean of the four nat differences, joint bootstrap over players.
  python experiments/mtconf_cmp.py"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'
EV = {'R1 C3 single colour (es)': ('q_k0_q0es', 'k0_q0es', '', 'mt0'), 'R2 D2 on the C3 questions (e)': ('q_k0_q0e', 'k0_q0e', 'D2', 'D2mt0'), 'R3 C3 pipeline 1 (e)': ('q_k1_q0e', 'k1_q0e', '', 'mt0'), 'R4 D1 single colour (es)': ('q_k0_q0esRD1', 'k0_q0esRD1', 'D1', 'D1mt0'),
      'discovery: C3 pipeline 0 (e)': ('q_k0_q0e', 'k0_q0e', '', 'mt0'), 'discovery: D2 single colour (es)': ('q_k0_q0esRD2', 'k0_q0esRD2', 'D2', 'D2mt0')}
FORMS = {'d1qm .50/.25/.25': (.5, .25, .25), 'F* .25/0/.75': (.25, 0, .75), '.30/0/.70': (.3, 0, .7), '.20/0/.80': (.2, 0, .8), '.50/.125/.375': (.5, .125, .375), '.50/0/.50': (.5, 0, .5), 'mt0 alone': (0, 0, 1), 'production .50/.50/0': (.5, .5, 0)}
D = {}
for name, (qf, suf, tb, tm) in EV.items():
    fs = [f'{O}/{n}_{t}{suf}.npy' for t in (tb, tm) for n in ('set', 'setN')] + [f'{O}/{n}_{tb}{suf}.npy' for n in ('gbm', 'gbmN')]
    if not all(os.path.exists(f) for f in fs): print(f'{name}: caches missing, skipped ({[f for f in fs if not os.path.exists(f)][:2]})'); continue
    q = np.load(f'{O}/{qf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; ld = lambda n, t: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2; G, S, M = ld('gbm', tb), ld('set', tb), ld('set', tm)
    nat = np.bincount(qy[np.unique(qp, return_index=True)[1]], minlength=10); nat = nat / nat.sum(); sizes = [n for n in (5, 10, 15, 20) if (qn == n).sum() >= 200]; w = np.zeros(len(qy))
    for n in sizes: k = qn == n; sh = np.bincount(qy[k], minlength=10) / k.sum(); w[k] = (nat / np.maximum(sh, 1e-9))[qy[k]] / k.sum() / len(sizes)
    we = np.zeros(len(qy))
    for n in sizes: we[qn == n] = 1 / (qn == n).sum() / len(sizes)   # eq: sizes weighted equally, no class re-weighting (PLAN 2026-11-11 04:32: the test follows the availability structure of the harness, not the natural mix)
    D[name] = dict(qp=qp, qn=qn, w=w, we=we, sizes=sizes, sc={k: scores(decide(a * G + b * S + c * M), qy) for k, (a, b, c) in FORMS.items()})
players = np.unique(np.concatenate([d['qp'] for d in D.values()])); r = np.random.default_rng(0); BS = [r.choice(players, len(players)) for _ in range(1000)]
for d in D.values(): d['idx'] = {p: np.flatnonzero(d['qp'] == p) for p in np.unique(d['qp'])}
def stat(d, a, c, ps=None, wt='w'):
    ii = np.arange(len(d['qp'])) if ps is None else np.concatenate([d['idx'][p] for p in ps if p in d['idx']]); x = d['sc'][a][ii] - d['sc'][c][ii]; w = d[wt][ii] if wt else np.ones(len(ii)); return (x * w).sum() / w.sum()
ci = lambda o: f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'; ref = 'd1qm .50/.25/.25'
for name, d in D.items():
    print(f'== {name}: {len(d["qp"])} questions, sizes in nat {d["sizes"]} ({[int((d["qn"] == n).sum()) for n in d["sizes"]]})')
    for k in FORMS:
        nat_ = (d['sc'][k] * d['w']).sum() / d['w'].sum(); eq_ = (d['sc'][k] * d['we']).sum() / d['we'].sum(); line = f'  {k:22s} micro {d["sc"][k].mean():.4f} eq {eq_:.4f} nat {nat_:.4f} | ' + ' '.join(f'n{n} {d["sc"][k][d["qn"] == n].mean():.3f}' for n in d['sizes'])
        if k != ref: line += f' | vs d1qm: eq {ci([stat(d, k, ref, ps, "we") for ps in BS])} nat {ci([stat(d, k, ref, ps) for ps in BS])}'
        print(line, flush=True)
conf = [d for n, d in D.items() if n.startswith('R')]
if conf:
    print(f'== POOLED over the {len(conf)} confirmation evaluations (mean of the nat differences, joint bootstrap over players)')
    for k in FORMS:
        if k != ref: print(f'  {k:22s} eq {ci([np.mean([stat(d, k, ref, ps, "we") for d in conf]) for ps in BS])} | per evaluation (eq): ' + ' '.join(f'{stat(d, k, ref, None, "we"):+.4f}' for d in conf) + f' | nat {ci([np.mean([stat(d, k, ref, ps) for d in conf]) for ps in BS])}')
    sc_ = [d for n, d in D.items() if n.startswith('R') and 'single' in n]
    if sc_:
        print('== single-colour confirmation evaluations only (eq)')
        for k in FORMS:
            if k != ref: print(f'  {k:22s} eq {ci([np.mean([stat(d, k, ref, ps, "we") for d in sc_]) for ps in BS])}')
