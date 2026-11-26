"""Label distribution of the test questions without labels (black-box shift estimation, Lipton et al. 2018): the confusion matrix
P(predicted | true) from the simulated questions (5 all-moves pipelines averaged, natural prior, decide) and the distribution of our
predictions on the 800 test questions give pi_test by constrained least squares. Bootstrap over questions on both sides.
Then: what would the right prior be worth? Simulated questions resampled to pi_test, decisions under the natural prior vs under pi_test.
  python experiments/test_prior.py"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd
from scipy.optimize import nnls
from common import decide, score_metric
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']; z0 = np.load('runs/cv_ABa0_v5/oof.npz'); y, player = z0['label'].astype(int), z0['player']
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; SIM = []
for seed in (0, 1):
    rng = np.random.default_rng(seed); qy = []; qn = []
    for p, ii in by.items():
        if len(ii) < 9: continue
        for _ in range(3):
            n = int(rng.integers(5, min(20, len(ii)) + 1)); i = rng.choice(ii, n, replace=False); qy.append(y[i[0]]); qn.append(n)
    R = np.mean([np.load(f'data_proc/exp/qprob/a{k}_q{seed}.npy') for k in range(5)], 0); SIM.append((R, np.array(qy)))
R = np.concatenate([s[0] for s in SIM]); qy = np.concatenate([s[1] for s in SIM]); pri = np.asarray(json.load(open('runs/cv_AB_v5/meta.json'))['prior_natural_players'])
Z = [np.load(f'submission_{n}_probs.npz', allow_pickle=False) for n in ('rank', 'fixed', 'nsetR', 'nsetF')]; qid = Z[0]['qid']; Q = np.mean([z['probs'] for z in Z], 0); pub = np.array([str(q).startswith('pub') for q in qid])
def conf(R, qy):
    C = np.zeros((10, 10)); d = decide(R)
    for j in range(10): C[:, j] = np.bincount(d[qy == j], minlength=10) / max((qy == j).sum(), 1)
    return C
def solve(C, mu):
    A = np.vstack([C, 50 * np.ones((1, 10))]); b = np.concatenate([mu, [50.0]]); w = nnls(A, b)[0]; return w / w.sum()
def est(Qt, B=400):
    r = np.random.default_rng(0); mu = np.bincount(decide(Qt), minlength=10) / len(Qt); p0 = solve(conf(R, qy), mu); bs = []
    for _ in range(B):
        i = r.integers(0, len(qy), len(qy)); j = r.integers(0, len(Qt), len(Qt)); bs.append(solve(conf(R[i], qy[i]), np.bincount(decide(Qt[j]), minlength=10) / len(Qt)))
    return p0, np.std(bs, 0)
print('classes             ', ' '.join(f'{c:>5s}' for c in L)); print('training players    ', ' '.join(f'{x:5.3f}' for x in pri)); print('simulated questions ', ' '.join(f'{x:5.3f}' for x in np.bincount(qy, minlength=10) / len(qy)))
print('test predictions    ', ' '.join(f'{x:5.3f}' for x in np.bincount(decide(Q), minlength=10) / len(Q)))
for name, m in (('all 800', np.ones(len(Q), bool)), ('public', pub), ('private', ~pub)):
    p, se = est(Q[m]); print(f'BBSE {name:14s} ', ' '.join(f'{x:5.3f}' for x in p)); print('   se               ', ' '.join(f'{x:5.3f}' for x in se))
pt, _ = est(Q); pt = np.maximum(pt, 0.02); pt /= pt.sum()
# value of the right prior: simulated questions resampled to the target distribution, natural-prior decisions vs decisions with the prior swapped
def value(target, name):
    r = np.random.default_rng(1); w = target / (np.bincount(qy, minlength=10) / len(qy)); pw = w[qy] / w[qy].sum(); out = []
    for _ in range(200):
        i = r.choice(len(qy), 4000, p=pw); Pn = R[i]; Pt = Pn / pri * target; Pt /= Pt.sum(1, keepdims=True); Pu = Pn / pri; Pu /= Pu.sum(1, keepdims=True)
        out.append((score_metric(decide(Pn), qy[i]), score_metric(decide(Pt), qy[i]), score_metric(decide(Pu), qy[i])))
    o = np.array(out); print(f'if the test follows {name}: natural-prior decisions {o[:, 0].mean():.4f}, decisions with that prior {o[:, 1].mean():.4f} ({(o[:, 1] - o[:, 0]).mean():+.4f} +- {(o[:, 1] - o[:, 0]).std():.4f}), uniform-prior decisions {o[:, 2].mean():.4f}')
value(pri, 'the training players'); value(np.full(10, .1), 'a uniform distribution'); value(pt, 'the BBSE estimate')
