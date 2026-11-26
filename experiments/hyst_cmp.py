"""Hysteresis decision rule (2026-11-15, after the first public score of the E29 file): answer = the reference answer (the same models WITHOUT the channel, i.e.
submission_d1q.csv in production) unless the new posterior prefers its own answer by an expected-score margin >= delta. Harness: paired difference to the plain
decide() of the new posterior, pooled over the three single-colour evaluations (joint bootstrap over players), and the share of answers that differ from the base.
  python experiments/hyst_cmp.py XTAG [DELTAS=0.02,0.03,0.05,0.08]"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; x = sys.argv[1]; DL = [float(v) for v in (sys.argv[2] if len(sys.argv) > 2 else '0.02,0.03,0.05,0.08').split(',')]; K = 10; Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.)); D = []
for tp, suf in (('D2', 'k0_q0esRD2'), ('D1', 'k0_q0esRD1'), ('D2', 'k1_q1esRD2')):
    q = np.load(f'{O}/q_{suf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; fam = lambda n, t: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
    pb = (fam('gbm', tp) + fam('set', tp)) / 2; px = (fam('gbm', tp + 'x' + x) + fam('set', tp + 'x' + x)) / 2; a, b = decide(px), decide(pb); ES = px @ S; mar = ES[np.arange(len(a)), a] - ES[np.arange(len(a)), b]
    D.append(dict(qy=qy, qp=qp, qn=qn, a=a, b=b, mar=mar, sa=scores(a, qy), sb=scores(b, qy), idx={p: np.flatnonzero(qp == p) for p in np.unique(qp)}))
players = np.unique(np.concatenate([d['qp'] for d in D])); r = np.random.default_rng(0); BS = [r.choice(players, len(players)) for _ in range(500)]
def pooled(f):
    pt = np.mean([f(d).mean() for d in D]); bs = [np.mean([f(d)[np.concatenate([d['idx'][p] for p in ps if p in d['idx']])].mean() for d in D]) for ps in BS]; return pt, np.percentile(bs, 2.5), np.percentile(bs, 97.5)
print(f'channel {x}: plain decide() of the new posterior gains {pooled(lambda d: d["sa"] - d["sb"])[0]:+.4f} over the base and changes {np.mean([np.mean(d["a"] != d["b"]) for d in D]):.3f} of the answers')
for dl in DL:
    def fin(d): return np.where((d['a'] != d['b']) & (d['mar'] >= dl), d['a'], d['b'])
    pt, lo, hi = pooled(lambda d: scores(fin(d), d['qy']) - d['sa']); g = pooled(lambda d: scores(fin(d), d['qy']) - d['sb'])[0]; chg = np.mean([np.mean(fin(d) != d['b']) for d in D])
    bys = '  '.join(f'n{n} {np.mean([np.mean((scores(fin(d), d["qy"]) - d["sa"])[d["qn"] == n]) for d in D if (d["qn"] == n).sum() >= 200]):+.4f}' for n in (5, 10, 15, 20))
    print(f'   delta {dl:.2f}: against plain decide {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]; gain over the base {g:+.4f}; answers changed {chg:.3f}; by size {bys}')
