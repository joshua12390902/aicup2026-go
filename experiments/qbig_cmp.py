"""Paired comparison of pipelines on the same evaluation questions (caches of experiments/qset_big.py, which draws the questions of every
TAG from the games of the C3 pipeline). Per TAG: question GBMs (two sets) x 0.5 + set models (two sets) x 0.5, as production.
  python experiments/qbig_cmp.py SEED K MODE TAG [TAG ...]      MODE - | e | te;   e.g.  0 0 e C3 D1"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from common import decide
from agg_compare import scores, macro
seed, K, MODE, tags = int(sys.argv[1]), int(sys.argv[2]), ('' if sys.argv[3] == '-' else sys.argv[3]), sys.argv[4:]; OUT = 'data_proc/exp/qbig'
q = np.load(f'{OUT}/q_k{K}_q{seed}{MODE}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']
ld = lambda n, t: np.load(f'{OUT}/{n}_{"" if t == "C3" else t}k{K}_q{seed}{MODE}.npy')
R = {}
for t in tags:
    g = (ld('gbm', t) + ld('gbmN', t)) / 2; s = (ld('set', t) + ld('setN', t)) / 2; R[f'{t} GBM'] = g; R[f'{t} set'] = s; R[t] = (g + s) / 2
b = tags[0]
for t in tags[1:]:
    for w in (1, 2, 4): R[f'{b} x 1 + {t} x {w}'] = (R[b] + w * R[t]) / (1 + w)
if len(tags) > 2: R['all equal'] = sum(R[t] for t in tags) / len(tags); R['last x 2 + others'] = (sum(R[t] for t in tags) + R[tags[-1]]) / (len(tags) + 1)
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, c, Z):
    o = [Z[a][ii].mean() - Z[c][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
print(f'{len(qy)} questions, {len(pp)} players, seed {seed}, pipeline {K}, mode "{MODE}"; differences against {b} (GBM + set)')
for k in R: print(f'{k:22s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} | n5 {S[k][qn == 5].mean():.3f} n10 {S[k][qn == 10].mean():.3f} n15 {S[k][qn == 15].mean():.3f} n20 {S[k][qn == 20].mean():.3f}' + ('' if k == b else f' | score {boot(k, b, S)} logloss {boot(k, b, L)}'), flush=True)
