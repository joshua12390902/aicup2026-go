"""Is the real test consistent with an exactly class-balanced design (80 questions per class of 800)? Goodness of fit of the free-form
MAP-EM class-mix estimate (experiments/prior_adapt2.py, kappa = 25): its sampling distribution on simulated tests with exactly 80
questions per class, and with the natural mix, against the estimate on the real test probabilities.   python experiments/prior_fit.py"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from prior_adapt2 import p, qy, nat, map_em, lam_hat
from common import LEVELS
r = np.random.default_rng(1); idx = [np.flatnonzero(qy == c) for c in range(10)]; K = 25
def draw(counts): return np.concatenate([r.choice(idx[c], n) for c, n in enumerate(counts)])
E = {'balanced (80 each)': np.array([map_em(p[draw([80] * 10)], K) for _ in range(400)]), 'natural': np.array([map_em(p[draw(r.multinomial(800, nat))], K) for _ in range(400)])}
files = ['submission_agg_gbmOC3_probs.npz', 'submission_agg_gbmONC3_probs.npz', 'submission_agg_gbmOC3b_probs.npz', 'submission_agg_gbmONC3b_probs.npz', 'submission_agg_gbmOC1_probs.npz', 'submission_agg_gbmONC1_probs.npz', 'submission_agg_gbmOF_probs.npz', 'submission_agg_gbmONF_probs.npz']
Z = [np.load(f) for f in files]; T = np.mean([z['probs'] for z in Z], 0); pub = np.array([q.startswith('pub') for q in Z[0]['qid']]); t = map_em(T, K)
print('classes            ', '    '.join(f'{l:>3s}' for l in LEVELS))
for k, e in E.items(): print(f'{k:19s} mean %', ' '.join(f'{v:6.1f}' for v in 100 * e.mean(0))); print(f'{"":19s} sd   %', ' '.join(f'{v:6.1f}' for v in 100 * e.std(0)))
print(f'{"real test":19s}      %', ' '.join(f'{v:6.1f}' for v in 100 * t))
for k, e in E.items():
    m, C = e.mean(0), np.cov(e.T) + 1e-9 * np.eye(10); Ci = np.linalg.pinv(C); d2 = lambda x: float((x - m) @ Ci @ (x - m)); sim = np.array([d2(x) for x in e]); print(f'distance of the real test from "{k}" (Mahalanobis^2): {d2(t):.1f}; simulated tests: median {np.median(sim):.1f}, 95% {np.percentile(sim, 95):.1f}, 99% {np.percentile(sim, 99):.1f}; share of simulated tests farther away: {np.mean(sim > d2(t)):.3f}')
for nm, m_ in (('public', pub), ('private', ~pub)): print(f'{nm} 400: MAP-EM %', ' '.join(f'{v:5.1f}' for v in 100 * map_em(T[m_], K)), ' lambda_hat', lam_hat(T[m_]))
