"""Partial paired comparison from the caches of experiments/qset_big.py that exist so far (question GBMs / set models separately).
  python experiments/qbig_part.py TAG [TAG ...]     against C3, seed 0, pipeline 0, mode e"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; q = np.load(f'{O}/q_k0_q0e.npz'); qy, qp = q['qy'], q['qp']; fn = lambda n, t: f'{O}/{n}_{"" if t == "C3" else t}k0_q0e.npy'; ld = lambda n, t: np.load(fn(n, t))
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def cmp(name, a, b):
    sa, sb = scores(decide(a), qy), scores(decide(b), qy); la, lb = -np.log(a[np.arange(len(qy)), qy] + 1e-9), -np.log(b[np.arange(len(qy)), qy] + 1e-9); d = [sa[i].mean() - sb[i].mean() for i in B]; dl = [la[i].mean() - lb[i].mean() for i in B]
    print(f'{name:44s} {sa.mean():.4f} vs {sb.mean():.4f}  score {np.mean(d):+.4f} [{np.percentile(d, 2.5):+.4f}, {np.percentile(d, 97.5):+.4f}]  logloss {la.mean():.4f} vs {lb.mean():.4f}  {np.mean(dl):+.4f} [{np.percentile(dl, 2.5):+.4f}, {np.percentile(dl, 97.5):+.4f}]')
fam = lambda t, a, b: (ld(a, t) + ld(b, t)) / 2 if os.path.exists(fn(a, t)) and os.path.exists(fn(b, t)) else None
g0, s0 = fam('C3', 'gbm', 'gbmN'), fam('C3', 'set', 'setN')
for t in sys.argv[1:]:
    g, s = fam(t, 'gbm', 'gbmN'), fam(t, 'set', 'setN')
    if g is not None: cmp(f'{t} question GBMs vs C3 question GBMs', g, g0)
    if s is not None: cmp(f'{t} set models vs C3 set models', s, s0)
    if g is not None and s is not None:
        cmp(f'{t} (GBM + set) vs C3 (GBM + set)', (g + s) / 2, (g0 + s0) / 2); cmp(f'{t} + C3 (all four families) vs C3', (g + s + g0 + s0) / 4, (g0 + s0) / 2)
