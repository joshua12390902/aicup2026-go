"""E02 follow-up: the fixed-symmetry pipeline FC3 against / inside the production candidate (harness form of submission_d1qm:
GBM family = mean of C3 and D2 question GBMs, set family = mean of C3, D2 and mt0 set models, then 50/50; NB the chain's WM=0.5 gives mt0 one half of the set family, not one third:
+0.0002 [-0.0006, +0.0011] over this form, review 2026-11-08), on the 15,648 harness questions
(caches of experiments/qset_big.py, mode e, seed 0, pipeline 0). Paired bootstrap by player (1000 draws).
  python experiments/e02_prod.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; q = np.load(f'{O}/q_k0_q0e.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']
ld = lambda n, t: np.load(f'{O}/{n}_{t}k0_q0e.npy')
fam = lambda t: ((ld('gbm', t) + ld('gbmN', t)) / 2, (ld('set', t) + ld('setN', t)) / 2)
gC, sC = fam(''); gD, sD = fam('D2'); gM, sM = fam('mt0'); gF, sF = fam('FC3')
m = lambda *a: sum(a) / len(a)
R = {'production (C3 GBM+set)': m(gC, sC),
     'candidate d1qm: GBM(C3,D2) + set(C3,D2,mt0)': m(m(gC, gD), m(sC, sD, sM)),
     '+FC3 both: GBM(C3,D2,FC3) + set(C3,D2,mt0,FC3)': m(m(gC, gD, gF), m(sC, sD, sM, sF)),
     '+FC3 set only: GBM(C3,D2) + set(C3,D2,mt0,FC3)': m(m(gC, gD), m(sC, sD, sM, sF)),
     'replace C3 by FC3: GBM(FC3,D2) + set(FC3,D2,mt0)': m(m(gF, gD), m(sF, sD, sM)),
     'C3 half FC3 half: GBM(C3/2,FC3/2,D2) + set(C3/2,FC3/2,D2,mt0)': m(m(m(gC, gF), gD), m(m(sC, sF), sD, sM)),
     'd1q form + FC3: GBM(C3,D2,FC3) + set(C3,D2,FC3)': m(m(gC, gD, gF), m(sC, sD, sF))}
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, c, Z): o = [Z[a][ii].mean() - Z[c][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
base = 'candidate d1qm: GBM(C3,D2) + set(C3,D2,mt0)'
print(f'{len(qy)} questions, {len(pp)} players; differences against the production candidate ({base})')
for k in R: print(f'{k:66s} micro {S[k].mean():.4f} logloss {L[k].mean():.4f} | n5 {S[k][qn == 5].mean():.3f} n10 {S[k][qn == 10].mean():.3f} n15 {S[k][qn == 15].mean():.3f} n20 {S[k][qn == 20].mean():.3f}' + ('' if k == base else f' | score {boot(k, base, S)} logloss {boot(k, base, L)}'), flush=True)
# answer-level agreement of the candidate with/without FC3
a0, a1 = decide(R[base]), decide(R['+FC3 both: GBM(C3,D2,FC3) + set(C3,D2,mt0,FC3)']); print(f'answers changed by adding FC3: {(a0 != a1).mean():.4f} of questions')
print('E02_PROD_DONE')
