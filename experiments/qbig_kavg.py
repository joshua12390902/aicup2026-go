"""Review follow-up (2026-11-08): the harness scores ONE pipeline (K=0) while production averages the 5 pipelines of every group. This
script uses the mode-e caches of all five C3 pipelines (data_proc/exp/qbig/{gbm,gbmN,set,setN}_k{0..4}_q0e.npy, identical questions) to
measure (1) how much the 5-pipeline mean gains over a single pipeline per family and for the production form, (2) whether the GBM/set weight
and (3) the mt0 mix-in (only the K=0 mt0 model exists: set_mt0k0_q0e) still hold when the other families are 5-pipeline means. Paired
bootstrap by player (1000 draws).
  python experiments/qbig_kavg.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')); os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; KS = range(5)
qs = [np.load(f'{O}/q_k{k}_q0e.npz') for k in KS]; qy, qp, qn = qs[0]['qy'], qs[0]['qp'], qs[0]['qn']
for z in qs[1:]: assert all(np.array_equal(z[c], qs[0][c]) for c in ('qy', 'qp', 'qn')), 'caches drawn on different questions'
ld = lambda n, k, t='': np.load(f'{O}/{n}_{t}k{k}_q0e.npy')
G = [(ld('gbm', k) + ld('gbmN', k)) / 2 for k in KS]; S = [(ld('set', k) + ld('setN', k)) / 2 for k in KS]
M0 = (ld('set', 0, 'mt0') + ld('setN', 0, 'mt0')) / 2
Gm, Sm = sum(G) / 5, sum(S) / 5
R = {'single K=0 production (GBM .5 + set .5)': (G[0] + S[0]) / 2}
for k in KS: R[f'single K={k} production'] = (G[k] + S[k]) / 2
R['5-mean production'] = (Gm + Sm) / 2
R['GBM family single K=0'] = G[0]; R['GBM family 5-mean'] = Gm; R['set family single K=0'] = S[0]; R['set family 5-mean'] = Sm
R['5-mean GBM .4 + set .6'] = .4 * Gm + .6 * Sm; R['5-mean GBM .6 + set .4'] = .6 * Gm + .4 * Sm
R['5-mean GBM .5 + (set 5-mean .5 + mt0 K=0 .5) .5 (d1qm form)'] = .5 * Gm + .5 * (Sm + M0) / 2
R['single K=0 GBM .5 + (set .5 + mt0 .5) .5 (d1qm form)'] = .5 * G[0] + .5 * (S[0] + M0) / 2
R['5-mean GBM .5 + mt0 K=0 .5 (replace set)'] = .5 * Gm + .5 * M0
Sc = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, c, Z):
    o = [Z[a][ii].mean() - Z[c][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
print(f'{len(qy)} questions, {len(pp)} players, mode e, C3 pipelines K=0..4; answers: single-K production forms agree pairwise '
      + ' '.join(f'{(decide(R[f"single K={a} production"]) == decide(R[f"single K={b} production"])).mean():.3f}' for a in KS for b in KS if a < b))
def row(k, ref): print(f'{k:62s} micro {Sc[k].mean():.4f} logloss {L[k].mean():.4f} | n5 {Sc[k][qn == 5].mean():.3f} n10 {Sc[k][qn == 10].mean():.3f} n15 {Sc[k][qn == 15].mean():.3f} n20 {Sc[k][qn == 20].mean():.3f}' + ('' if ref is None else f' | vs {ref[:28]}: score {boot(k, ref, Sc)} logloss {boot(k, ref, L)}'), flush=True)
b = 'single K=0 production (GBM .5 + set .5)'
for k in R:
    if k.startswith('single K=') and k != b: row(k, b)
row(b, None); row('5-mean production', b)
print('mean of the five single-K micro scores: %.4f' % np.mean([Sc[f'single K={k} production'].mean() for k in KS]))
row('GBM family 5-mean', 'GBM family single K=0'); row('set family 5-mean', 'set family single K=0')
b5 = '5-mean production'
for k in ('5-mean GBM .4 + set .6', '5-mean GBM .6 + set .4', '5-mean GBM .5 + (set 5-mean .5 + mt0 K=0 .5) .5 (d1qm form)', '5-mean GBM .5 + mt0 K=0 .5 (replace set)'): row(k, b5)
row('single K=0 GBM .5 + (set .5 + mt0 .5) .5 (d1qm form)', b)
print('mt0 mix-in gain, single-K harness vs 5-mean harness: %s vs %s' % (boot('single K=0 GBM .5 + (set .5 + mt0 .5) .5 (d1qm form)', b, Sc), boot('5-mean GBM .5 + (set 5-mean .5 + mt0 K=0 .5) .5 (d1qm form)', b5, Sc)))
