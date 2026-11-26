"""Decoding under an unknown test class prior. Simulated tests of 800 questions (sizes 5/10/15/20 from experiments/qset_big.py; blend
GBM x 0.4 + set x 0.6 of pipeline C3 d0) drawn with the class mix natural^l for a known l; strategies:
  natural (current), alpha = 0.5 / 0.7 / 1 (divide the posterior by natural^alpha), oracle (alpha = 1 - l),
  adaptive: estimate lambda on the 800 questions themselves by the one-parameter marginal likelihood (experiments/test_lambda.py, no labels)
  and decode with alpha = 1 - lambda_hat (clipped to [0, 1]); adaptive-shrunk: alpha = 1 - (lambda_hat + 1) / 2 ... half way to natural.
Reports the mean score of each strategy and the paired difference to natural over the draws.   python experiments/prior_adapt.py"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig/'; g = (np.load(O + 'gbm_k0_q0.npy') + np.load(O + 'gbmN_k0_q0.npy')) / 2; s = (np.load(O + 'set_k0_q0.npy') + np.load(O + 'setN_k0_q0.npy')) / 2; p = .4 * g + .6 * s
z = np.load('runs/cv_ABC3d0_v5/oof.npz'); y = z['label'].astype(int); player = z['player']
by = {int(q): gg.values for q, gg in pd.Series(np.arange(len(y))).groupby(player)}; pls = np.array(sorted(by)); rq = np.random.default_rng(0)
Q = [(q, rq.choice(by[q], min(int(rq.choice([5, 10, 15, 20])), len(by[q])), replace=False)) for q in pls for _ in range(2)]; qy = np.array([y[by[q][0]] for q, _ in Q])
nat = np.asarray(json.load(open('runs/cv_ABC3d0_v5/meta.json'))['prior_natural_players']); LAM = np.linspace(-1, 2, 61); W = np.stack([(nat ** l / (nat ** l).sum()) / nat for l in LAM])
def lam_hat(P): return LAM[int(np.argmax(np.log(P @ W.T).sum(0)))]
def dec(P, al): u = P / nat ** al; return decide(u / u.sum(1, keepdims=True))
r = np.random.default_rng(0); print('true l | natural | alpha .5 | alpha .7 | alpha 1 | oracle | adaptive | adaptive-shrunk || differences to natural: alpha .7, adaptive [5%..95% over draws], adaptive-shrunk | lambda_hat mean (sd)')
for l in (0., .3, .6, 1.):
    w = (nat ** l / (nat ** l).sum())[qy] / nat[qy]; w /= w.sum(); R = []; LH = []
    for _ in range(400):
        ii = r.choice(len(p), 800, p=w); P = p[ii]; yy = qy[ii]; lh = lam_hat(P); LH.append(lh); sc = lambda al: scores(dec(P, al), yy).mean()
        R.append([sc(0), sc(.5), sc(.7), sc(1), sc(1 - l), sc(float(np.clip(1 - lh, 0, 1))), sc(float(np.clip(1 - (lh + 1) / 2, 0, 1)))])
    R = np.array(R); m = R.mean(0); d7 = R[:, 2] - R[:, 0]; da = R[:, 5] - R[:, 0]; ds = R[:, 6] - R[:, 0]
    print(f'  {l:.1f}  | {m[0]:.4f} | {m[1]:.4f} | {m[2]:.4f} | {m[3]:.4f} | {m[4]:.4f} | {m[5]:.4f} | {m[6]:.4f} || {d7.mean():+.4f}, {da.mean():+.4f} [{np.percentile(da, 5):+.4f}, {np.percentile(da, 95):+.4f}], {ds.mean():+.4f} | {np.mean(LH):+.2f} ({np.std(LH):.2f})')
