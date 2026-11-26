"""Small post-processing knobs of the final blend, measured on the harness caches of one channel with NESTED cross-validation over player folds (2026-11-17).
  python -I experiments/diag_1117/postproc_knobs.py [XTAG=oid_m12r] [EVALS=D2:0:0,D1:0:0,D2:1:1] [GROUP_SUFFIX=]
Knobs (current setting in brackets): family weight of the set model w_set [.5]; weight of the 5/10/15/20-size ('N') version inside each family w_N [.5];
pooling of the four components lin / geo [lin]; temperature T of the final posterior, p ** (1/T) renormalised [1]; per-size temperatures [1, 1, 1, 1].
Nested CV: for each player fold f the knobs are chosen on the other four folds (pooled over the evaluations) by mean log-loss, then applied to fold f;
the reported gain is the paired difference against the current setting on the held-out folds (bootstrap over players). Decisions with decide() of src/common.py.
The in-sample optimum of the grid is printed for information only.
EQ=1 (review 2026-11-17): only questions of the test sizes 5/10/15/20, each size weighted equally inside each evaluation (the test has 100 questions
per size per split; about 25% of the harness questions are capped at 6-19 games) - selection and the reported gains both use this weighting."""
import os, sys, itertools
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
XT = sys.argv[1] if len(sys.argv) > 1 else 'oid_m12r'; EVS = [e.split(':') for e in (sys.argv[2] if len(sys.argv) > 2 else 'D2:0:0,D1:0:0,D2:1:1').split(',')]; GS = sys.argv[3] if len(sys.argv) > 3 else ''
O = 'data_proc/exp/qbig'; zf = np.load('runs/cv_ABD2d0_v5/oof.npz'); pf = np.full(int(zf['player'].max()) + 1, -1); pf[zf['player']] = zf['fold']
E1 = np.exp(-1); KK = np.arange(10)
A = dict(g=[], gN=[], s=[], sN=[], y=[], p=[], n=[], f=[], e=[])
for j, (tp, seed, K) in enumerate(EVS):
    suf = f'k{K}_q{seed}esR{tp}'; t = f'{tp}{GS}x{XT}'; q = np.load(f'{O}/q_{suf}.npz')
    for k, nm in (('g', 'gbm'), ('gN', 'gbmN'), ('s', 'set'), ('sN', 'setN')): A[k].append(np.load(f'{O}/{nm}_{t}{suf}.npy').astype(np.float64))
    A['y'].append(q['qy']); A['p'].append(q['qp']); A['n'].append(q['qn']); A['f'].append(pf[q['qp']]); A['e'].append(np.full(len(q['qy']), j))
A = {k: np.concatenate(v) for k, v in A.items()}
EQ = os.environ.get('EQ', '') == '1'
if EQ: keep = np.isin(A['n'], (5, 10, 15, 20)); A = {k: v[keep] for k, v in A.items()}
y, fo, ev, qn, qp = A['y'], A['f'], A['e'], A['n'], A['p']; N = len(y); assert (fo >= 0).all(); ar = np.arange(N)
WQ = np.ones(N)
if EQ:
    for j in range(len(EVS)):
        for n in (5, 10, 15, 20): m = (ev == j) & (qn == n); WQ[m] = 1. / m.sum()
L = {k: np.log(np.clip(A[k], 1e-12, 1)) for k in ('g', 'gN', 's', 'sN')}
def post(ws, wn, pool, T):
    w = {'g': (1 - ws) * (1 - wn), 'gN': (1 - ws) * wn, 's': ws * (1 - wn), 'sN': ws * wn}
    if pool == 'lin': P = sum(w[k] * A[k] for k in w); lp = np.log(np.clip(P, 1e-12, 1))
    else: lp = sum(w[k] * L[k] for k in w)
    lp = lp / T; lp = lp - lp.max(1, keepdims=True); P = np.exp(lp); return P / P.sum(1, keepdims=True)
def score(P): d = np.abs(decide(P) - y); return np.where(d == 0, 1., np.where(d == 1, E1, 0.))
ll = lambda P: -np.log(P[ar, y] + 1e-12)
def pooled(v, m, w=None):   # mean over evaluations of the (weighted) mean within evaluation (as oid_cmp.py; EQ: equal weight per size)
    w = WQ if w is None else w; return np.mean([np.average(v[m & (ev == j)], weights=w[m & (ev == j)]) for j in range(len(EVS))])
WS = [.3, .4, .5, .6, .7]; WN = [.25, .5, .75]; PO = ['lin', 'geo']; TS = [.8, .85, .9, .95, 1., 1.05, 1.1, 1.15, 1.2, 1.25]
G = list(itertools.product(WS, WN, PO, TS)); base = (.5, .5, 'lin', 1.); P0 = post(*base); S0, L0 = score(P0), ll(P0)
LL = {}; SC = {}
for c in G: P = post(*c); LL[c] = ll(P); SC[c] = score(P)
print(f'{XT}{GS}{" (EQ: sizes 5/10/15/20, equal weight per size)" if EQ else ""}: {N} questions over {len(EVS)} evaluations; current setting score {pooled(S0, ar >= 0):.4f} logloss {pooled(L0, ar >= 0):.4f}')
bi = min(G, key=lambda c: pooled(LL[c], ar >= 0)); bs = max(G, key=lambda c: pooled(SC[c], ar >= 0))
print(f'  in-sample (information only): best by logloss {bi}: score {pooled(SC[bi], ar >= 0) - pooled(S0, ar >= 0):+.4f} logloss {pooled(LL[bi], ar >= 0) - pooled(L0, ar >= 0):+.4f} | best by score {bs}: {pooled(SC[bs], ar >= 0) - pooled(S0, ar >= 0):+.4f} / {pooled(LL[bs], ar >= 0) - pooled(L0, ar >= 0):+.4f}')
for name, sub in (('w_set only', [c for c in G if c[1:] == (.5, 'lin', 1.)]), ('w_N only', [c for c in G if (c[0], c[2], c[3]) == (.5, 'lin', 1.)]), ('pooling only', [c for c in G if (c[0], c[1], c[3]) == (.5, .5, 1.)]),
                  ('temperature only', [c for c in G if c[:3] == (.5, .5, 'lin')]), ('full grid', G)):
    print(f'  {name}: in-sample logloss by setting: ' + ', '.join(f'{c}: {pooled(LL[c], ar >= 0) - pooled(L0, ar >= 0):+.4f}/{pooled(SC[c], ar >= 0) - pooled(S0, ar >= 0):+.4f}' for c in sub) if len(sub) <= 10 else f'  {name}: {len(sub)} settings')
    dS = np.zeros(N); dL = np.zeros(N); picks = []
    for f in range(5):
        tr = fo != f; c = min(sub, key=lambda c_: pooled(LL[c_], tr)); picks.append(c); m = fo == f; dS[m] = SC[c][m] - S0[m]; dL[m] = LL[c][m] - L0[m]
    players = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in players}; r = np.random.default_rng(0)
    bo = [(np.mean([np.average(dS[ii][ev[ii] == j], weights=WQ[ii][ev[ii] == j]) for j in range(len(EVS))]), np.mean([np.average(dL[ii][ev[ii] == j], weights=WQ[ii][ev[ii] == j]) for j in range(len(EVS))])) for ii in (np.concatenate([idx[p] for p in r.choice(players, len(players))]) for _ in range(300))]
    bo = np.array(bo); print(f'    NESTED ({name}): picks {picks}; score {pooled(dS, ar >= 0):+.4f} [{np.percentile(bo[:, 0], 2.5):+.4f}, {np.percentile(bo[:, 0], 97.5):+.4f}]  logloss {pooled(dL, ar >= 0):+.4f} [{np.percentile(bo[:, 1], 2.5):+.4f}, {np.percentile(bo[:, 1], 97.5):+.4f}]', flush=True)
# per-size temperatures on the current blend
lp0 = np.log(np.clip(P0, 1e-12, 1)); dS = np.zeros(N); dL = np.zeros(N); picks = []
def withT(m, T): lp = lp0[m] / T; lp -= lp.max(1, keepdims=True); P = np.exp(lp); return P / P.sum(1, keepdims=True)
for f in range(5):
    pk = {}
    for n in (5, 10, 15, 20):
        tr = (fo != f) & (qn == n); T = min(TS, key=lambda T_: np.mean([(-np.log(withT(tr & (ev == j), T_)[np.arange((tr & (ev == j)).sum()), y[tr & (ev == j)]] + 1e-12)).mean() for j in range(len(EVS))])); pk[n] = T
        m = (fo == f) & (qn == n); P = withT(m, T); d = np.abs(decide(P) - y[m]); dS[m] = np.where(d == 0, 1., np.where(d == 1, E1, 0.)) - S0[m]; dL[m] = -np.log(P[np.arange(m.sum()), y[m]] + 1e-12) - L0[m]
    picks.append(pk)
players = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in players}; r = np.random.default_rng(0)
bo = np.array([(np.mean([np.average(dS[ii][ev[ii] == j], weights=WQ[ii][ev[ii] == j]) for j in range(len(EVS))]), np.mean([np.average(dL[ii][ev[ii] == j], weights=WQ[ii][ev[ii] == j]) for j in range(len(EVS))])) for ii in (np.concatenate([idx[p] for p in r.choice(players, len(players))]) for _ in range(300))])
print(f'  NESTED (per-size temperature): picks {picks}; score {pooled(dS, ar >= 0):+.4f} [{np.percentile(bo[:, 0], 2.5):+.4f}, {np.percentile(bo[:, 0], 97.5):+.4f}]  logloss {pooled(dL, ar >= 0):+.4f} [{np.percentile(bo[:, 1], 2.5):+.4f}, {np.percentile(bo[:, 1], 97.5):+.4f}]')
