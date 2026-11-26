"""E29 idea check (2026-11-15): is a player's rank at game time related to WHICH opening they played? If a player's games with the same opening tend to be against
opponents of the same label (beyond the player's overall profile), a profile localised by opening similarity would be sharper than the global one.
Pairs of games of the same storing player and colour, even games, both opponents identified (posterior >= MINP), different opponents; by the length of the common
prefix of the player's OWN first moves: agreement of the two opponents' labels, against pairs of the same player with unrelated openings.
  python profile_local.py OIDFILE [MINP=0.5]"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); o = np.load(sys.argv[1]); MINP = float(sys.argv[2]) if len(sys.argv) > 2 else .5; idx = o['idx']; g = np.load('data_proc/v11/games.npz'); mv = np.load('data_proc/v11/moves.npy', mmap_mode='r')
pl = g['player'][idx].astype(np.int64); col = g['color'][idx].astype(int); hd = g['hd'][idx].astype(int); plab = o['plab']; ti = o['topi'][:, 0].astype(np.int64); tp = o['topp'][:, 0]; ok = (o['train'][:, :10].sum(1) > .5) & (hd == 0) & (tp >= MINP)
ii = np.flatnonzero(ok); L = 24; seq = np.asarray(mv)[(g['move_ptr'][idx[ii]][:, None] + np.arange(L)[None, :]).ravel()].reshape(len(ii), L).astype(np.int64); own = np.where(col[ii, None] == 0, seq[:, 0::2], seq[:, 1::2])   # the storing player's first 12 own moves
P = pl[ii]; C = col[ii]; Q = ti[ii]; LQ = plab[Q]; r = np.random.default_rng(0); order = np.lexsort((C, P)); b = np.flatnonzero(np.r_[True, (P[order][1:] != P[order][:-1]) | (C[order][1:] != C[order][:-1]), True]); res = []
for k in range(len(b) - 1):
    gr = order[b[k]:b[k + 1]]
    if len(gr) < 8: continue
    m = min(len(gr) * 6, 600); a1 = r.choice(gr, m); a2 = r.choice(gr, m); keep = (a1 != a2) & (Q[a1] != Q[a2]); a1, a2 = a1[keep], a2[keep]
    if not len(a1): continue
    eq = own[a1] == own[a2]; pref = np.where(eq.all(1), 12, np.argmin(eq, 1)); d = np.abs(LQ[a1] - LQ[a2]); res.append(np.c_[np.full(len(a1), P[gr[0]]), pref, d])
R = np.concatenate(res); pf, d = R[:, 1], R[:, 2]; print(f'{sys.argv[1]}: {ok.sum()} even games with an identified opponent (>= {MINP}); {len(R)} within-player same-colour pairs with different opponents, {len(np.unique(R[:, 0]))} players')
print('common prefix of the OWN first moves -> the two opponents have the same label / labels within one class / mean |difference|')
for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 12)):
    m = (pf >= lo) & (pf <= hi)
    if m.sum() > 200: print(f'   prefix {lo}-{hi}: {m.sum():7d} pairs ({m.mean():.3f}); same label {np.mean(d[m] == 0):.3f} +- {np.sqrt(np.mean(d[m] == 0) * (1 - np.mean(d[m] == 0)) / m.sum()):.3f}; within one {np.mean(d[m] <= 1):.3f}; mean |d| {d[m].mean():.3f}')
# within-player control: the same statistic after removing each player's own level (pairs are compared inside the same player only, so this is already within-player; report the pooled slope)
import numpy.linalg as la
x = np.minimum(pf, 8).astype(float); u, inv = np.unique(R[:, 0], return_inverse=True); xm = x - (np.bincount(inv, weights=x) / np.bincount(inv))[inv]; ym = (d == 0) - (np.bincount(inv, weights=(d == 0).astype(float)) / np.bincount(inv))[inv]
sl = (xm * ym).sum() / (xm * xm).sum(); res_ = ym - sl * xm; se = np.sqrt((np.bincount(inv, weights=xm * res_) ** 2).sum()) / (xm * xm).sum(); print(f'within-player slope of P(same label) per extra common own move: {sl:+.4f} +- {se:.4f} (clustered by player)')
