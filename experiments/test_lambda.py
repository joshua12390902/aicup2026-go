"""One-parameter estimate of the test class prior: pi_lambda proportional to natural^lambda (lambda = 1: players-per-class prior of the
training questions, lambda = 0: balanced). Marginal likelihood of the question posteriors under pi: prod_q sum_c p_nat(c | x_q) pi(c) / pi_nat(c).
A single parameter is well conditioned where the free 10-class EM / BBSE estimates degenerated (PLAN 11/02, 11/05). Calibration of the
estimator on the simulated questions of experiments/qset_big.py (all players, sizes 5/10/15/20): resample 800 questions with the class
mix of natural^l for known l and look at the estimate. Then the same estimate on the test probabilities (no labels are used anywhere).
  python experiments/test_lambda.py"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd
O = 'data_proc/exp/qbig/'; g = (np.load(O + 'gbm_k0_q0.npy') + np.load(O + 'gbmN_k0_q0.npy')) / 2
z = np.load('runs/cv_ABC3d0_v5/oof.npz'); y = z['label'].astype(int); player = z['player']
by = {int(q): gg.values for q, gg in pd.Series(np.arange(len(y))).groupby(player)}; pls = np.array(sorted(by)); rq = np.random.default_rng(0)
Q = [(q, rq.choice(by[q], min(int(rq.choice([5, 10, 15, 20])), len(by[q])), replace=False)) for q in pls for _ in range(2)]; qy = np.array([y[by[q][0]] for q, _ in Q])
nat = np.asarray(json.load(open('runs/cv_ABC3d0_v5/meta.json'))['prior_natural_players']); LAM = np.linspace(-1, 2, 61)
def pri(l): v = nat ** l; return v / v.sum()
def est(P):
    ll = [np.log((P * (pri(l) / nat)).sum(1)).sum() for l in LAM]; return LAM[int(np.argmax(ll))], np.asarray(ll)
r = np.random.default_rng(0); print('calibration on simulated questions (800 per draw, 300 draws): true lambda -> estimate mean, sd, 5%..95%')
for l in (0., .5, 1.):
    w = pri(l)[qy] / nat[qy]; w /= w.sum(); E = [est(g[r.choice(len(g), 800, p=w)])[0] for _ in range(300)]; print(f'  true {l:.1f}: {np.mean(E):+.2f} sd {np.std(E):.2f}  [{np.percentile(E, 5):+.2f}, {np.percentile(E, 95):+.2f}]')
files = ['submission_agg_gbmOC3_probs.npz', 'submission_agg_gbmONC3_probs.npz', 'submission_agg_gbmOC3b_probs.npz', 'submission_agg_gbmONC3b_probs.npz', 'submission_agg_gbmOC1_probs.npz', 'submission_agg_gbmONC1_probs.npz', 'submission_agg_gbmOF_probs.npz', 'submission_agg_gbmONF_probs.npz']
Z = [np.load(f) for f in files]; qid = Z[0]['qid']; T = np.mean([z_['probs'] for z_ in Z], 0); pub = np.array([q.startswith('pub') for q in qid])
for name, m in (('all 800', np.ones(len(T), bool)), ('public 400', pub), ('private 400', ~pub)):
    l, ll = est(T[m]); ok = LAM[ll > ll.max() - 1.92]; print(f'test, {name}: lambda = {l:+.2f}  (log-likelihood within 1.92 of the maximum: {ok.min():+.2f} .. {ok.max():+.2f}); log-lik natural - balanced = {ll[np.argmin(np.abs(LAM - 1))] - ll[np.argmin(np.abs(LAM))]:+.2f}')
for name, f in (('C3 pipelines only', files[:4]), ('fixed pipelines only', files[6:])):
    T2 = np.mean([np.load(f_)['probs'] for f_ in f], 0); l, ll = est(T2); print(f'test, {name}: lambda = {l:+.2f}')
