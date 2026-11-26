"""Transfer check for the knobs of postproc_knobs.py (2026-11-17): does a family / size-version weight chosen on a single-group harness keep its sign on the
production-shaped multi-group blend? Only the old channel oid2p has every group cached on the same questions (D2 questions, seeds 0 and 1, K 0; groups
D2:1, D1own:2, C3own:1, C1own:1 = production weights without F). Paired differences against the current setting (w_set .5, w_N .5), bootstrap over players.
  [EQ=1] python -I experiments/diag_1117/postproc_transfer.py      EQ=1: only questions of sizes 5/10/15/20, equal weight per size (as the test)"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
O = 'data_proc/exp/qbig'; E1 = np.exp(-1); W = {'D2': 1, 'D1own': 2, 'C3own': 1, 'C1own': 1}; R = {}
for seed in (0, 1):
    suf = f'k0_q{seed}esRD2'; q = np.load(f'{O}/q_{suf}.npz'); C = {g: {n: np.load(f'{O}/{n}_{g}xoid2p{suf}.npy').astype(np.float64) for n in ('gbm', 'gbmN', 'set', 'setN')} for g in W}
    w = np.ones(len(q['qy']))
    if os.environ.get('EQ', '') == '1':
        w = np.zeros(len(q['qy']))
        for n in (5, 10, 15, 20): m = q['qn'] == n; w[m] = 1. / m.sum()
    R[seed] = dict(y=q['qy'], qp=q['qp'], C=C, w=w)
def post(C, groups, ws, wn):
    tot = sum(groups.values()); return sum(gw / tot * ((1 - ws) * ((1 - wn) * C[g]['gbm'] + wn * C[g]['gbmN']) + ws * ((1 - wn) * C[g]['set'] + wn * C[g]['setN'])) for g, gw in groups.items())
def sc(P, y): d = np.abs(decide(P) - y); return np.where(d == 0, 1., np.where(d == 1, E1, 0.))
ll = lambda P, y: -np.log(P[np.arange(len(y)), y] + 1e-12)
for gname, groups in (('single group D2 (oid2p)', {'D2': 1}), ('production blend D2:1,D1:2,C3:1,C1:1 (oid2p)', W)):
    print(gname)
    for ws, wn in ((.6, .5), (.6, .25), (.5, .25), (.4, .5), (.7, .5)):
        D = []
        for seed, r in R.items():
            P0 = post(r['C'], groups, .5, .5); P1 = post(r['C'], groups, ws, wn); D.append((r['qp'], sc(P1, r['y']) - sc(P0, r['y']), ll(P1, r['y']) - ll(P0, r['y']), r['w']))
        players = np.unique(np.concatenate([d[0] for d in D])); idx = [{p: np.flatnonzero(d[0] == p) for p in np.unique(d[0])} for d in D]; rg = np.random.default_rng(0); bs = []
        for _ in range(500):
            ps = rg.choice(players, len(players)); bs.append([np.mean([(lambda ii: np.average(d[k][ii], weights=d[3][ii]))(np.concatenate([ix[p] for p in ps if p in ix])) for d, ix in zip(D, idx)]) for k in (1, 2)])
        bs = np.array(bs); pt = [np.mean([np.average(d[k], weights=d[3]) for d in D]) for k in (1, 2)]
        print(f'   w_set {ws} w_N {wn}: score {pt[0]:+.4f} [{np.percentile(bs[:, 0], 2.5):+.4f}, {np.percentile(bs[:, 0], 97.5):+.4f}]  logloss {pt[1]:+.4f} [{np.percentile(bs[:, 1], 2.5):+.4f}, {np.percentile(bs[:, 1], 97.5):+.4f}]')
