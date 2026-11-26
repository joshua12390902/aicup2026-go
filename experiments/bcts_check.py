"""BCTS class-bias check (research/reports/圍棋段位預測架構調查.md direction #38; Alexandari et al. 2020): on the 15,648-question OOF
probabilities of the production blend (GBM 0.5 + set 0.5 of the qset_big caches; also the +mt0 candidate), fit a temperature T and a
sum-to-zero class bias b_k by NLL on 4 player-folds, apply to the 5th (z_k = log p_k / T + b_k, softmax), decode, and compare with
T = 1, b = 0 by paired bootstrap over players. Temperature alone was measured before (gamma = 1 best); the bias is the new part.
Pre-registered threshold: >= +0.001 with CI excluding 0 AND every class's answer share moves < 2 pt (otherwise it is a prior change in
disguise; the uniform prior scored -0.0176 on the public board).   python experiments/bcts_check.py [TAG=C3]"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from scipy.optimize import minimize
from common import decide, LEVELS
from agg_compare import scores
TAG = sys.argv[1] if len(sys.argv) > 1 else 'C3'; O = 'data_proc/exp/qbig'; CT = '' if TAG == 'C3' else TAG
q = np.load(f'{O}/q_k0_q0e.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; ld = lambda n: np.load(f'{O}/{n}_{CT}k0_q0e.npy')
g = (ld('gbm') + ld('gbmN')) / 2; s = (ld('set') + ld('setN')) / 2; forms = {'GBM 0.5 + set 0.5 (production)': .5 * g + .5 * s}
if os.path.exists(f'{O}/set_{CT}mt0k0_q0e.npy'): forms['GBM 0.5 + set(+mt0) 0.5 (candidate)'] = .5 * g + .5 * (s + (np.load(f'{O}/set_{CT}mt0k0_q0e.npy') + np.load(f'{O}/setN_{CT}mt0k0_q0e.npy')) / 2) / 2
pp = np.unique(qp); r = np.random.default_rng(0); folds = {p: i % 5 for i, p in enumerate(r.permutation(pp))}; qf = np.array([folds[p] for p in qp])
idx = {p: np.flatnonzero(qp == p) for p in pp}; rb = np.random.default_rng(1); B = [np.concatenate([idx[p] for p in rb.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, b): o = [a[i].mean() - b[i].mean() for i in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
def apply(P, th):
    T = np.exp(th[0]); b = np.concatenate([th[1:], [-th[1:].sum()]]); z = np.log(P + 1e-9) / T + b; z -= z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)
def fit(P, y):
    nll = lambda th: -np.log(apply(P, th)[np.arange(len(y)), y] + 1e-9).mean(); return minimize(nll, np.zeros(10), method='L-BFGS-B').x
for name, P in forms.items():
    Q = np.zeros_like(P); ths = []
    for fd in range(5):
        tr, te = qf != fd, qf == fd; th = fit(P[tr], qy[tr]); Q[te] = apply(P[te], th); ths.append(th)
    th = np.mean(ths, 0); S0, S1 = scores(decide(P), qy), scores(decide(Q), qy); L0, L1 = -np.log(P[np.arange(len(qy)), qy] + 1e-9), -np.log(Q[np.arange(len(qy)), qy] + 1e-9)
    a0, a1 = np.bincount(decide(P), minlength=10) / len(qy), np.bincount(decide(Q), minlength=10) / len(qy)
    print(f'{name}: T = {np.exp(th[0]):.3f}, bias b_k = ' + ' '.join(f'{v:+.3f}' for v in np.concatenate([th[1:], [-th[1:].sum()]])))
    print(f'  score {S0.mean():.4f} -> {S1.mean():.4f}  diff {boot(S1, S0)} | logloss {L0.mean():.4f} -> {L1.mean():.4f}  diff {boot(L1, L0)}')
    print('  answer share change (pt): ' + ' '.join(f'{LEVELS[k]} {100 * (a1[k] - a0[k]):+.1f}' for k in range(10)) + f' | max |change| {100 * np.abs(a1 - a0).max():.1f} pt')
    by = ' '.join(f'n{n} {S1[qn == n].mean() - S0[qn == n].mean():+.4f}' for n in (5, 10, 15, 20)); print(f'  by size: {by}')
print('BCTS_DONE')
