"""Paired comparison of any caches of experiments/qset_big.py that share the evaluation questions.
  python experiments/qbig_any.py SEED K SPEC0 SPEC1 ...     SPEC = TAG/SUFFIX, e.g. C3/es  C3/esS  D1/esRD1  (SUFFIX = MODE + 'R<REF>' if REF != C3)
Per spec: question GBMs (two sets), set models (two sets) and their 50/50 mean (the production form); differences against SPEC0."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from common import decide
from agg_compare import scores
seed, K = int(sys.argv[1]), int(sys.argv[2]); specs = [a.split('/') for a in sys.argv[3:]]; O = 'data_proc/exp/qbig'
fn = lambda n, t, suf: f'{O}/{n}_{"" if t == "C3" else t}k{K}_q{seed}{suf}.npy'; q = np.load(f'{O}/q_k{K}_q{seed}{specs[0][1]}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']
for t, suf in specs[1:]: q2 = np.load(f'{O}/q_k{K}_q{seed}{suf}.npz'); assert len(q2['qy']) == len(qy) and (q2['qp'] == qp).all() and (q2['qn'] == qn).all(), f'{t}/{suf}: different evaluation questions'
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
S = lambda a: scores(decide(a), qy); LL = lambda a: -np.log(a[np.arange(len(qy)), qy] + 1e-9)
def boot(a, b): o = [a[i].mean() - b[i].mean() for i in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
def fam(t, suf):
    out = {}
    for name, a, b in (('GBM', 'gbm', 'gbmN'), ('set', 'set', 'setN')):
        if os.path.exists(fn(a, t, suf)) and os.path.exists(fn(b, t, suf)): out[name] = (np.load(fn(a, t, suf)) + np.load(fn(b, t, suf))) / 2
    if len(out) == 2: out['GBM+set'] = (out['GBM'] + out['set']) / 2
    return out
print(f'{len(qy)} questions, {len(pp)} players, sizes {np.bincount(qn, minlength=21)[[5, 10, 15, 20]].tolist()} of 5/10/15/20 (mean {qn.mean():.1f}); baseline {"/".join(specs[0])}'); base = fam(*specs[0])
for t, suf in specs:
    for name, P in fam(t, suf).items():
        s, l = S(P), LL(P); line = f'{t + "/" + suf:14s} {name:8s} micro {s.mean():.4f} logloss {l.mean():.4f} | ' + ' '.join(f'n{a}-{b} {s[(qn >= a) & (qn <= b)].mean():.3f}' for a, b in ((5, 5), (6, 10), (11, 15), (16, 20)) if ((qn >= a) & (qn <= b)).sum() > 50)
        if [t, suf] != specs[0] and name in base: line += f' | vs baseline: score {boot(s, S(base[name]))} logloss {boot(l, LL(base[name]))}'
        print(line, flush=True)
if len(specs) > 1:
    F = [fam(*sp) for sp in specs]
    if all('GBM+set' in f_ for f_ in F): P = sum(f_['GBM+set'] for f_ in F) / len(F); print(f'mean of all specs (GBM+set): micro {S(P).mean():.4f} logloss {LL(P).mean():.4f} | vs baseline: score {boot(S(P), S(base["GBM+set"]))} logloss {boot(LL(P), LL(base["GBM+set"]))}')
