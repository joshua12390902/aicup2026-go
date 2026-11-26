"""E16 self-distillation (player-level label refinement) comparison, 2026-11-08 (user request). Reads the harness caches of C3 pipeline 0,
mode e (15,648 questions): base GBM / set / mt0 families and the QLOSS=sd set families (students trained on (1 - a) one-hot + a teacher,
cross-fitted teachers; experiments/qset_big.py). Blocks: set family alone, production form (GBM .5 + set .5), d1qm form (GBM .5 + set .25
+ mt0 .25); within a block every row is compared with the first row by a paired bootstrap over players (all sizes, n5..n20, logloss).
Pre-registered primary comparison: production form with the sd50 set family vs the base production form; >= +0.003 with the CI excluding
0 -> candidate (retrain the production set models with SD); the other alphas and forms are secondary. Also prints teacher diagnostics.
  python experiments/sd_cmp.py [sd50 sd30 sd70]"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide, NUM_CLASSES
from agg_compare import scores
O = 'data_proc/exp/qbig'; q = np.load(f'{O}/q_k0_q0e.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']
ld = lambda n, t='': np.load(f'{O}/{n}_{t}k0_q0e.npy')
G = (ld('gbm') + ld('gbmN')) / 2; S = (ld('set') + ld('setN')) / 2; M = (ld('set', 'mt0') + ld('setN', 'mt0')) / 2
al = [a for a in (sys.argv[1:] or ['sd50', 'sd30', 'sd70']) if os.path.exists(f'{O}/set_{a}k0_q0e.npy') and os.path.exists(f'{O}/setN_{a}k0_q0e.npy')]; SD = {a: (ld('set', a) + ld('setN', a)) / 2 for a in al}
print('alphas with caches:', al)
R = {'set family: base': S}
for a in al: R[f'set family: {a}'] = SD[a]
R[f'set family: (base + {al[0]}) / 2'] = (S + SD[al[0]]) / 2
R['production: base (GBM .5 + set .5)'] = .5 * G + .5 * S
for a in al: R[f'production: {a}'] = .5 * G + .5 * SD[a]
R[f'production: set (base + {al[0]}) / 2'] = .5 * G + .25 * S + .25 * SD[al[0]]
R['d1qm form: base (GBM .5 + set .25 + mt0 .25)'] = .5 * G + .25 * S + .25 * M
for a in al: R[f'd1qm form: {a}'] = .5 * G + .25 * SD[a] + .25 * M
R[f'd1qm form: set (base + {al[0]}) / 2'] = .5 * G + .125 * S + .125 * SD[al[0]] + .25 * M
Sc = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, c, Z, mask=None):
    o = [(Z[a][ii] - Z[c][ii])[mask[ii]].mean() if mask is not None else (Z[a][ii] - Z[c][ii]).mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
print(f'{len(qy)} questions, {len(pp)} players; per-size scores and paired differences against the first row of each block')
ref = None
for k in R:
    blk = k.split(':')[0]
    if ref is None or not ref.startswith(blk): ref = k
    line = f'{k:46s} micro {Sc[k].mean():.4f} logloss {L[k].mean():.4f} | n5 {Sc[k][qn == 5].mean():.3f} n10 {Sc[k][qn == 10].mean():.3f} n15 {Sc[k][qn == 15].mean():.3f} n20 {Sc[k][qn == 20].mean():.3f}'
    if k != ref: line += f' | vs {ref.split(":")[1].strip()[:12]}: all {boot(k, ref, Sc)} n5 {boot(k, ref, Sc, qn == 5)} n20 {boot(k, ref, Sc, qn == 20)} logloss {boot(k, ref, L)}'
    print(line, flush=True)
for N_ in ('', 'N'):
    f = f'{O}/sdT{N_}_k0_q0e.npz'
    if not os.path.exists(f): continue
    z = np.load(f); P, y = z['post'], z['label']; am = P.argmax(1); d = am - y
    print(f'teacher posteriors ({f}): {len(y)} (player, eval-fold) pairs; argmax = label {(am == y).mean():.3f}; |argmax - label| >= 2 {(np.abs(d) >= 2).mean():.3f}; mean p(label) {P[np.arange(len(y)), y].mean():.3f}; mean p(label +- 1) {(P[np.arange(len(y)), y] + np.where(y > 0, P[np.arange(len(y)), np.maximum(y - 1, 0)], 0) + np.where(y < 9, P[np.arange(len(y)), np.minimum(y + 1, 9)], 0)).mean():.3f}')
    print('  by label (D..6D): argmax = label ' + ' '.join(f'{(am[y == c] == c).mean():.2f}' for c in range(NUM_CLASSES)) + ' | mean argmax - label ' + ' '.join(f'{d[y == c].mean():+.2f}' for c in range(NUM_CLASSES)) + ' | mean p(label) ' + ' '.join(f'{P[y == c, c].mean():.2f}' for c in range(NUM_CLASSES)))
