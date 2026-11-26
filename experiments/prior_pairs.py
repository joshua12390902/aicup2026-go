"""How informative is a paired public upload (natural decoding vs the prior divided out to the power alpha) about the class mix of the test?
From the large test-like evaluation (experiments/qset_big.py caches, C3 pipeline 0, question GBMs + set models): draw 400 questions like a
public set (100 each of 5/10/15/20 games) under each hypothesis for the class mix, decode both ways, public-score difference alpha - natural.
  python experiments/prior_pairs.py"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; q = np.load(f'{O}/q_k0_q0e.npz'); qy, qn = q['qy'], q['qn']; ld = lambda n: np.load(f'{O}/{n}_k0_q0e.npy'); P = ((ld('gbm') + ld('gbmN')) / 2 + (ld('set') + ld('setN')) / 2) / 2
nat = np.asarray(json.load(open('runs/cv_AB_v5/meta.json'))['prior_natural_players']); print('natural prior (players) %:', (nat * 100).round(1).tolist())
H = {'natural': nat, 'balanced': np.full(10, .1), 'estimated mix (MAP-EM)': np.array([11.2, 10.7, 13.1, 8.7, 10.75, 8.4, 9.5, 10.0, 9.2, 8.3]) / 100}
dec = lambda a: decide(P / nat ** a / (P / nat ** a).sum(1, keepdims=True)); S = {a: scores(dec(a), qy) for a in (0, .5, 1)}; D = {a: dec(a) for a in (0, .5, 1)}
pool = {(n, k): np.flatnonzero((qn == n) & (qy == k)) for n in (5, 10, 15, 20) for k in range(10)}; r = np.random.default_rng(0)
print(f'{"hypothesis":24s} {"alpha":>5s}  public-score difference (alpha - natural), mean +- sd over 3000 simulated public sets | answers changed of 400 | P(difference > 0)')
for h, pi in H.items():
    pi = pi / pi.sum(); out = {a: [] for a in (.5, 1)}; ch = {a: [] for a in (.5, 1)}
    for _ in range(3000):
        ii = np.concatenate([r.choice(pool[(n, k)], c) for n in (5, 10, 15, 20) for k, c in enumerate(r.multinomial(100, pi)) if c])
        for a in (.5, 1): out[a].append(S[a][ii].mean() - S[0][ii].mean()); ch[a].append((D[a][ii] != D[0][ii]).sum())
    for a in (.5, 1): o = np.array(out[a]); print(f'{h:24s} {a:5.1f}  {o.mean():+.4f} +- {o.std():.4f}   [{np.percentile(o, 5):+.4f}, {np.percentile(o, 95):+.4f}] (5-95%) | {np.mean(ch[a]):5.1f} | {(o > 0).mean():.2f}')
