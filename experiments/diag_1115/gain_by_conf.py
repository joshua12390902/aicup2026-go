"""E29: harness gain of the opponent-identity channel by how many opponents of a question were identified confidently (D2 single-colour evaluation, seed 0, pipeline 0).
The evaluation questions are regenerated with the harness's random stream (checked against the stored players / sizes)."""
import os, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
seed, K, TAG = int(sys.argv[1]) if len(sys.argv) > 1 else 0, int(sys.argv[2]) if len(sys.argv) > 2 else 0, sys.argv[3] if len(sys.argv) > 3 else 'D2'; suf = f'k{K}_q{seed}esR{TAG}'; O = 'data_proc/exp/qbig'
z = np.load(f'runs/cv_AB{TAG}d{K}_v5/oof.npz'); key = z['key'].astype(int); player = z['player']; g = np.load('data_proc/v11/games.npz'); HD = g['hd'][key]; col = g['color'][key].astype(int)
byR = {int(p): gg.values for p, gg in pd.Series(np.arange(len(key))).groupby(player)}; HD1 = HD < 2; byE = {p: ii[HD1[ii]] for p, ii in byR.items()}; rq = np.random.default_rng(seed); SZ = [5, 10, 15, 20]; Q = []
for p in sorted(byR):
    for _ in range(2):
        c = int(rq.integers(0, 2)); jj = byE[p][col[byE[p]] == c]; jj = jj if len(jj) >= 5 else byE[p][col[byE[p]] == 1 - c]
        if len(jj) >= 5: Q.append((p, rq.choice(jj, min(int(rq.choice(SZ)), len(jj)), replace=False)))
q = np.load(f'{O}/q_{suf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; assert len(Q) == len(qp) and (np.array([p for p, _ in Q]) == qp).all() and (np.array([len(i) for _, i in Q]) == qn).all(), 'questions not reproduced'
o = np.load('data_proc/exp/idnet/oid_t0.npz'); pos = np.full(int(o['idx'].max()) + 1, -1); pos[o['idx']] = np.arange(len(o['idx'])); conf = np.zeros(len(key)); r_ = pos[np.minimum(key, o['idx'].max())]; ok = (key <= o['idx'].max()) & (r_ >= 0); conf[ok] = o['train'][r_[ok], 10]
nc = np.array([(conf[i] > .9).sum() for _, i in Q]); sc = np.array([conf[i].sum() for _, i in Q]); fam = lambda n, t: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
pb = (fam('gbm', TAG) + fam('set', TAG)) / 2; px = (fam('gbm', TAG + 'xoid') + fam('set', TAG + 'xoid')) / 2; sb, sx = scores(decide(pb), qy), scores(decide(px), qy); ll = lambda P: -np.log(P[np.arange(len(qy)), qy] + 1e-9)
print(f'{suf}: {len(qy)} questions; d1q form base {sb.mean():.4f} -> with the channel {sx.mean():.4f} ({(sx - sb).mean():+.4f})')
print('by the NUMBER of opponents identified with player posterior > 0.9:')
for a, b in ((0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 99)):
    m = (nc >= a) & (nc <= b)
    if m.sum() >= 50: print(f'   {a}-{b}: {m.sum():5d} questions ({m.mean():.3f}), mean size {qn[m].mean():.1f}; base {sb[m].mean():.4f} -> {sx[m].mean():.4f} ({(sx - sb)[m].mean():+.4f} +- {(sx - sb)[m].std() / np.sqrt(m.sum()):.4f}); log-loss {ll(pb)[m].mean():.3f} -> {ll(px)[m].mean():.3f}')
fr = sc / qn; print('by the mean player posterior of the question (sum of the largest player posteriors / number of games):')
for a, b in ((0, .15), (.15, .25), (.25, .35), (.35, .45), (.45, .6), (.6, 1.01)):
    m = (fr >= a) & (fr < b)
    if m.sum() >= 50: print(f'   [{a}, {b}): {m.sum():5d} questions ({m.mean():.3f}), mean size {qn[m].mean():.1f}; base {sb[m].mean():.4f} -> {sx[m].mean():.4f} ({(sx - sb)[m].mean():+.4f} +- {(sx - sb)[m].std() / np.sqrt(m.sum()):.4f}); log-loss {ll(pb)[m].mean():.3f} -> {ll(px)[m].mean():.3f}')
fc = nc / qn; print('by the SHARE of opponents identified with player posterior > 0.9:')
for a, b in ((0, .001), (.001, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1.01)):
    m = (fc >= a) & (fc < b)
    if m.sum() >= 50: print(f'   [{a}, {b}): {m.sum():5d} questions ({m.mean():.3f}), mean size {qn[m].mean():.1f}; base {sb[m].mean():.4f} -> {sx[m].mean():.4f} ({(sx - sb)[m].mean():+.4f} +- {(sx - sb)[m].std() / np.sqrt(m.sum()):.4f}); log-loss {ll(pb)[m].mean():.3f} -> {ll(px)[m].mean():.3f}')
