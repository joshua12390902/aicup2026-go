"""E15 comparison (review 2026-11-08, models #3): do the C1 / F pipelines (question models trained on <= 16 games per player) hurt the set
and MT families on 15/20-game questions? Caches of experiments/qset_big.py mode e, K 0 (OWN=1 for C1own / Fown, QLOSS=mt0 for the MT family)
on the 15,648 C3 questions. Production-like blend: groups D2 (stand-in for D1) x 2, C3, C1, F x 1; GBM .5 + (set .5 + mt0 .5) .5, against the
same blend without C1 / F (or with C1 / F in the GBM family only). Paired bootstrap by player (1000 draws), per size.
  python experiments/own_cmp.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; q = np.load(f'{O}/q_k0_q0e.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']
def fam(n, t):
    fs = [f'{O}/{n}{x}_{t}k0_q0e.npy' for x in ('', 'N')]
    return (np.load(fs[0]) + np.load(fs[1])) / 2 if all(os.path.exists(f) for f in fs) else None
tags = {'C3': '', 'D2': 'D2', 'C1': 'C1own', 'F': 'Fown'}; G = {k: fam('gbm', t) for k, t in tags.items()}; S = {k: fam('set', t) for k, t in tags.items()}; M = {k: fam('set', t + 'mt0') for k, t in tags.items()}
print('caches: GBM', [k for k, v in G.items() if v is not None], 'set', [k for k, v in S.items() if v is not None], 'mt0', [k for k, v in M.items() if v is not None])
def mix(F, w):   # weighted mean over the groups present in F with weights w
    ks = [k for k in w if F.get(k) is not None]; return sum(w[k] * F[k] for k in ks) / sum(w[k] for k in ks)
R = {}
for name, F in (('GBM family', G), ('set family', S), ('mt0 family', M)):
    if F['C3'] is None: continue
    R[f'{name}: C3'] = F['C3']
    for k in ('C1', 'F'):
        if F[k] is not None: R[f'{name}: 2xC3 + {k}'] = (2 * F['C3'] + F[k]) / 3
    if F['C1'] is not None and F['F'] is not None: R[f'{name}: 2xC3 + C1 + F'] = (2 * F['C3'] + F['C1'] + F['F']) / 4
w_all = {'D2': 2, 'C3': 1, 'C1': 1, 'F': 1}; w_noCF = {'D2': 2, 'C3': 1}
if S['C1'] is not None and S['F'] is not None and G['D2'] is not None:
    setm = lambda w: (mix(S, w) + mix(M, w)) / 2 if M['C3'] is not None else mix(S, w)
    R['prod-like (D2 x2, C3, C1, F) all families'] = .5 * mix(G, w_all) + .5 * setm(w_all)
    R['prod-like without C1 / F'] = .5 * mix(G, w_noCF) + .5 * setm(w_noCF)
    R['prod-like, C1 / F in the GBM family only'] = .5 * mix(G, w_all) + .5 * setm(w_noCF)
Sc = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, c, Z, mask=None):
    o = [(Z[a][ii] - Z[c][ii])[mask[ii]].mean() if mask is not None else (Z[a][ii] - Z[c][ii]).mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
print(f'{len(qy)} questions, {len(pp)} players; per-size scores and paired differences against the first form of each block')
ref = None
for k in R:
    fam_ = k.split(':')[0] if ':' in k else 'prod-like'
    if ref is None or not ref.startswith(fam_): ref = k
    line = f'{k:46s} micro {Sc[k].mean():.4f} logloss {L[k].mean():.4f} | ' + ' '.join(f'n{n} {Sc[k][qn == n].mean():.3f}' for n in (5, 10, 15, 20))
    if k != ref: line += f' | vs {ref.split(": ")[-1][:22]}: all {boot(k, ref, Sc)} n15 {boot(k, ref, Sc, qn == 15)} n20 {boot(k, ref, Sc, qn == 20)} logloss {boot(k, ref, L)}'
    print(line, flush=True)
