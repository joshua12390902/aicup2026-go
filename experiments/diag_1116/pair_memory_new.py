"""Review 2026-11-16: pair memory of the identifications a candidate ADDS over a reference (single-fold, the statistic of experiments/diag_1115/pair_memory5.py).
G = a game of fold F stored under p, identified by the CANDIDATE as o at >= THR while the REFERENCE's largest posterior is < THR_REF (default THR: the new
identifications). B = a game stored under o whose opponent the 5-fold LINK file identifies as p at >= .5. Statistic: the share of the (G, B) combinations with B in
fold F. Without memory in the candidate it is >= 0.200 (the reference's own memory makes its failures slightly MORE likely when B is unseen, which pushes the
share up), so a share clearly BELOW 0.2 among the new identifications is a conservative sign that they depend on having trained on the pair's other game.
Also printed: the same statistic for all candidate identifications and for those the reference already had (>= THR_REF).
  python -I pair_memory_new.py LINK CAND REF [FOLD=0]
NOTE (verifier, same review): the printed standard errors come from a ROW bootstrap and are about 2x too narrow (pair-clustered se of the NEW share: 0.009 where
0.004 is printed; one pair of players can carry ~10% of the weight), and the null can sit below 0.2 for partners linked through the opening. Read it as a coarse check."""
import os, sys
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); g = np.load(f'{R}/data_proc/v11/games.npz'); PL = g['player'].astype(np.int64); rng = np.random.default_rng(1); F = int(sys.argv[4]) if len(sys.argv) > 4 else 0
L = np.load(sys.argv[1]); idx = L['idx'].astype(np.int64); pl = PL[idx]; NPL = len(L['plab']); gf = (idx * 2654435761 % 1000003) % 5; okL = (L['train'][:, :10].sum(1) > .5) & (L['topp'][:, 0] >= .5); tL = L['topi'][:, 0].astype(np.int64)
key = pl[okL] * NPL + tL[okL]; u, inv = np.unique(key, return_inverse=True); nall = np.bincount(inv, minlength=len(u)).astype(float); nF = np.bincount(inv, weights=(gf[okL] == F).astype(float), minlength=len(u))
C = np.load(sys.argv[2]); Rf = np.load(sys.argv[3]); assert (C['idx'] == idx).all() and (Rf['idx'] == idx).all()
okC = (gf == F) & (C['train'][:, :10].sum(1) > .5); pc = C['topp'][:, 0]; qc = C['topi'][:, 0].astype(np.int64); pr = Rf['topp'][:, 0]; qr = Rf['topi'][:, 0].astype(np.int64)
def stat(m, q):
    k = q[m] * NPL + pl[m]; pos = np.minimum(np.searchsorted(u, k), len(u) - 1); hit = u[pos] == k; a = np.where(hit, nall[pos], 0.); b = np.where(hit, nF[pos], 0.); bs = []
    for _ in range(300): w = rng.poisson(1., len(a)); bs.append((w * b).sum() / max((w * a).sum(), 1))
    return b.sum() / max(a.sum(), 1), float(np.std(bs)), int(m.sum()), int(hit.sum())
for thr in (.5, .9):
    for nm, m in (('all candidate identifications', okC & (pc >= thr)), ('NEW (reference < thr)', okC & (pc >= thr) & (pr < thr)), ('  new, reference < .2', okC & (pc >= thr) & (pr < .2)),
                  ('already in the reference (same player)', okC & (pc >= thr) & (pr >= thr) & (qr == qc)), ('reference only (lost by the candidate)', okC & (pc < thr) & (pr >= thr))):
        q = qr if nm.startswith('reference only') else qc; s, se, n, nh = stat(m, q); print(f'>= {thr}: {nm:42s} games {n:6d} (with a partner {nh:5d}): share of partner games in fold {F} {s:.4f} +- {se:.4f}  (z {(s - .2) / max(se, 1e-9):+.1f} against 0.2)')
