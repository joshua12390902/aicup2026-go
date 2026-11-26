"""The test-prior analysis of experiments/test_lambda.py / prior_adapt.py / prior_fit.py redone under test-like conditions: simulated
questions from handicap <= 1 games only (experiments/qset_big.py 0 0 e: production-style question models trained on all games, evaluated
on questions without handicap >= 2 games, exactly the situation of the test), blend GBM x 0.5 + set x 0.5.
  python experiments/prior_hd.py [probability files of the real test ...]"""
import sys, os, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from common import decide, LEVELS
from agg_compare import scores
O = 'data_proc/exp/qbig/'; ld = lambda n: np.load(O + n + '_k0_q0e.npy'); p = .25 * (ld('gbm') + ld('gbmN') + ld('set') + ld('setN'))
tabs = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl'] + [f'data_proc/kata_gamesC{i}.pkl' for i in (1, 2, 3)]
z = np.load('runs/cv_ABC3d0_v5/oof.npz'); y = z['label'].astype(int); player = z['player']; key = z['key'].astype(int)
T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key]; HD1 = np.nan_to_num(T['hd'].values.astype(float)) < 2
by = {int(q): g.values for q, g in pd.Series(np.arange(len(y))).groupby(player)}; pls = np.array(sorted(by)); byE = {q: ii[HD1[ii]] for q, ii in by.items()}; rq = np.random.default_rng(0)
Q = [(q, rq.choice(byE[q], min(int(rq.choice([5, 10, 15, 20])), len(byE[q])), replace=False)) for q in pls if len(byE[q]) >= 5 for _ in range(2)]; qy = np.array([y[by[q][0]] for q, _ in Q]); assert len(qy) == len(p)
nat = np.asarray(json.load(open('runs/cv_ABC3d0_v5/meta.json'))['prior_natural_players']); LAM = np.linspace(-1, 2, 61); W = np.stack([(nat ** l / (nat ** l).sum()) / nat for l in LAM])
def lam_hat(P): return LAM[int(np.argmax(np.log(P @ W.T).sum(0)))]
def map_em(P, kappa=25, it=200):
    pi = np.full(10, .1)
    for _ in range(it):
        r_ = P * (pi / nat); r_ /= r_.sum(1, keepdims=True); pi = (r_.sum(0) + kappa) / (len(P) + 10 * kappa)
    return pi
def dec(P, al): u = P / nat ** al; return decide(u / u.sum(1, keepdims=True))
r = np.random.default_rng(0); idx = [np.flatnonzero(qy == c) for c in range(10)]; draw = lambda counts: np.concatenate([r.choice(idx[c], n) for c, n in enumerate(counts)])
print(f'{len(p)} simulated questions without handicap >= 2 games; score natural decoding {scores(decide(p), qy).mean():.4f}')
print('score by decoding alpha under a known test mix (800 questions per draw, 300 draws):  alpha 0 (natural) / 0.5 / 0.75 / 1 (uniform) | lambda_hat mean (sd)')
SIM = {}
for name, mk in (('balanced, exactly 80 per class', lambda: [80] * 10), ('natural', lambda: r.multinomial(800, nat))):
    R = []; LH = []; E = []
    for _ in range(300):
        ii = draw(mk()); P = p[ii]; yy = qy[ii]; R.append([scores(dec(P, al), yy).mean() for al in (0, .5, .75, 1)]); LH.append(lam_hat(P)); E.append(map_em(P))
    m = np.mean(R, 0); E = np.array(E); SIM[name] = E; print(f'  {name:31s}: ' + ' / '.join(f'{v:.4f}' for v in m) + f'  (alpha 1 - alpha 0: {m[3] - m[0]:+.4f}) | {np.mean(LH):+.2f} ({np.std(LH):.2f})')
    print(f'  {"":31s}  MAP-EM mix % mean ' + ' '.join(f'{v:5.1f}' for v in 100 * E.mean(0)) + ' | sd ' + ' '.join(f'{v:.1f}' for v in 100 * E.std(0)))
for fs in [a.split(',') for a in sys.argv[1:]]:
    Z = [np.load(f) for f in fs]; Tt = np.mean([z_['probs'] for z_ in Z], 0); pub = np.array([q.startswith('pub') for q in Z[0]['qid']]); t = map_em(Tt)
    print(f'real test, {len(fs)} files ({fs[0]} ...): lambda_hat {lam_hat(Tt):+.2f} (public {lam_hat(Tt[pub]):+.2f}, private {lam_hat(Tt[~pub]):+.2f}); MAP-EM mix % ' + ' '.join(f'{v:5.1f}' for v in 100 * t))
    for name, E in SIM.items():
        m, Ci = E.mean(0), np.linalg.pinv(np.cov(E.T) + 1e-9 * np.eye(10)); d2 = lambda x: float((x - m) @ Ci @ (x - m)); sim = np.array([d2(x) for x in E]); print(f'    distance from "{name}": {d2(t):.1f} (simulated 95% {np.percentile(sim, 95):.1f}, 99% {np.percentile(sim, 99):.1f})')
print('classes: ' + ' '.join(LEVELS))
