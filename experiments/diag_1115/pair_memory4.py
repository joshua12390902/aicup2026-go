"""Pair memory, selection-free statistic (review of 2026-11-15 night; replaces the conclusion drawn from pair_memory2.py, whose comparison is biased towards 0:
it keeps only games identified at >= .5 and then compares their posteriors, so memory that lifts a borderline game over .5 fills the 'seen' group with weaker cases).
Identity models are cross-fitted by GAME fold (a hash of the game index). Take two games of the same pair of players {p, o}, G stored under p (opponent identified
as o) and B stored under o (opponent identified as p), both identified at >= THR by the model of their own fold. The model that scored G was trained on B's target
side (o's own moves against p) unless B is in G's fold. Without pair memory the fold of B is independent of G being identified, so the share of such (G, B)
combinations that lie in the SAME fold is 0.200. A share below 0.2 means that identifying both games is more likely when the scoring model has seen the other
game - memory of the pair, which cannot exist on the test (no game of a test player is in any training file).
Controls: same-file combinations (both games stored under p: the opponent side of a game in p's file is never trained on) must be at 0.2; placebo folds (iid
draws; other hash multipliers) on the same identified pairs give the null distribution.
  python pair_memory4.py OIDFILE[:NAME] [OIDFILE[:NAME] ...]        (5-fold files of experiments/idnet_feats.py / idnet_nbfuse.py)
Printed per file and threshold: other-file share +- bootstrap se over pairs (z against 0.2), the implied ratio P(both identified | seen) / P(both | unseen),
the same-file share, the placebo mean and sd, and the share of > .9 identifications that have an other-file partner.
Derived from the check scripts of the independent review of 2026-11-15."""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); g = np.load('data_proc/v11/games.npz'); PL = g['player'].astype(np.int64); rng = np.random.default_rng(12345)
def pair_stats(pl, t1, p1, ok, thr, fold, NPL, kmin=2, kmax=40):
    rows = np.flatnonzero(ok & (p1 >= thr)); s = pl[rows]; c = t1[rows]; a = np.minimum(s, c); b = np.maximum(s, c); u, inv, cnt = np.unique(a * NPL + b, return_inverse=True, return_counts=True)
    keep = (cnt[inv] >= kmin) & (cnt[inv] <= kmax); byA = (s == a).astype(np.int64); C = np.bincount((inv * 2 + byA) * 5 + fold[rows], weights=keep.astype(float), minlength=len(u) * 10).reshape(len(u), 2, 5); nA = C[:, 1].sum(1); nB = C[:, 0].sum(1)
    return dict(of_num=(C[:, 0] * C[:, 1]).sum(1), of_den=nA * nB, sf_num=(C[:, 0] * (C[:, 0] - 1)).sum(1) + (C[:, 1] * (C[:, 1] - 1)).sum(1), sf_den=nA * (nA - 1) + nB * (nB - 1), rows=rows, partner=(keep & ((nA * nB)[inv] > 0)))
def boot(num, den, B=300):
    m = den > 0; num, den = num[m], den[m]; bs = []
    for _ in range(B): w = rng.poisson(1., len(num)); bs.append((w * num).sum() / (w * den).sum())
    return num.sum() / den.sum(), float(np.std(bs)), int(m.sum())
for spec in sys.argv[1:]:
    f, name = (spec.split(':') + [os.path.basename(spec)])[:2]; o = np.load(f); idx = o['idx'].astype(np.int64); t1 = o['topi'][:, 0].astype(np.int64); p1 = o['topp'][:, 0].astype(np.float64); ok = o['train'][:, :10].sum(1) > .5; NPL = len(o['plab']); pl = PL[idx]
    gf = (idx * 2654435761 % 1000003) % 5; assert 'fold' not in o.files or (o['fold'] == gf).all(), 'game folds differ from the formula'; print(f'{name}:')
    for thr in (.5, .9):
        S = pair_stats(pl, t1, p1, ok, thr, gf, NPL); s, se, n = boot(S['of_num'], S['of_den']); s2, se2, n2 = boot(S['sf_num'], S['sf_den']); pi = []; pm = []
        for j in range(10):
            X = pair_stats(pl, t1, p1, ok, thr, rng.integers(0, 5, len(idx)), NPL); pi.append(X['of_num'].sum() / X['of_den'].sum()); X = pair_stats(pl, t1, p1, ok, thr, (idx * int(rng.integers(10 ** 8, 4 * 10 ** 9)) % 1000003) % 5, NPL); pm.append(X['of_num'].sum() / X['of_den'].sum())
        hi = p1[S['rows']] > .9
        print(f'   identified at >= {thr}: other-file same-fold share {s:.4f} +- {se:.4f} (z {(s - .2) / se:+.1f} against 0.2; {n} pairs; both-identified ratio seen / unseen {(1 - s) / (4 * s):.3f}) | same-file {s2:.4f} +- {se2:.4f} | placebo iid {np.mean(pi):.4f} (sd {np.std(pi):.4f}), other hash {np.mean(pm):.4f} (sd {np.std(pm):.4f}) | share of > .9 identifications with an other-file partner {S["partner"][hi].mean():.3f}', flush=True)
