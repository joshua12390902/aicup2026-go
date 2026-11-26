"""E29 step 1-2 (training data only).
1. How much identity information does ONE game carry? A player's opening model (first J own moves, absolute coordinates, naive Bayes) from 20 of their games of one colour
   scores their OTHER games of that colour against 200k game sides of other players.
2. Do the games a player played as the anonymous OPPONENT of other labelled players exist in the training set?  Weight every opponent side (same colour, even games, stored
   under other players) by its likelihood ratio and look at the labels of the players those games are stored under.  Control: the same with the TARGET sides of other players'
   games (certainly not the query player) - that measures style-rank correlation only.  If opponent-side candidates predict the query player's label much better than the
   control, true links exist."""
import sys, numpy as np, time
t0 = time.time(); z = np.load('own.npz'); OWN, lab, pl, col, hd = z['OWN'].astype(np.int64), z['label'].astype(int), z['player'], z['color'].astype(int), z['hd']
J = int(sys.argv[1]) if len(sys.argv) > 1 else 8; NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 20; NPL = int(sys.argv[3]) if len(sys.argv) > 3 else 300; ALPHA = 5.0; r = np.random.default_rng(0)
G = len(lab); ar = np.arange(G); Xt = OWN[ar, col, :J]; Xo = OWN[ar, 1 - col, :J]   # target-side / opponent-side opening of every game
res = {}
for c in (0, 1):
    tg = np.flatnonzero(col == c); og = np.flatnonzero(col == 1 - c)   # games whose target / opponent plays colour c
    pop = np.stack([np.bincount(np.concatenate([Xt[tg, j], Xo[og, j]]), minlength=361) + 1.0 for j in range(J)]); pop /= pop.sum(1, keepdims=True); lpop = np.log(pop)
    cnt = np.bincount(pl[tg], minlength=pl.max() + 1); elig = np.flatnonzero(cnt >= NQ + 20); qs = r.choice(elig, min(NPL, len(elig)), replace=False)
    og0 = og[hd[og] == 0]; tg0 = tg[hd[tg] == 0]; base_o = np.bincount(lab[og0], minlength=10) / len(og0); base_t = np.bincount(lab[tg0], minlength=10) / len(tg0)
    neg = r.choice(og, 200000, replace=False); out = []
    for p in qs:
        mine = tg[pl[tg] == p]; q = r.choice(mine, NQ, replace=False); rest = np.setdiff1d(mine, q); yl = int(lab[mine[0]])
        T = np.stack([np.log((np.bincount(Xt[q, j], minlength=361) + ALPHA * pop[j]) / (NQ + ALPHA)) - lpop[j] for j in range(J)])   # [J, 361] log likelihood ratio table
        s_pos = T[np.arange(J)[None, :], Xt[rest]].sum(1); ng = neg[pl[neg] != p]; s_neg = T[np.arange(J)[None, :], Xo[ng]].sum(1)
        thr = np.quantile(s_pos, [.5, .8]); fpr = [(s_neg >= t).mean() for t in thr]   # recall .5 / .2
        # step 2: label histograms weighted by the likelihood ratio (capped), opponent sides vs control target sides, even games, other players
        def bump(cand, X, base):
            cand = cand[pl[cand] != p]; s = T[np.arange(J)[None, :], X[cand]].sum(1); w = np.exp(np.minimum(s, 8.0)); h = np.bincount(lab[cand], weights=w, minlength=10) / w.sum(); top = cand[np.argsort(-s)[:200]]
            return np.log(h / base), np.bincount(lab[top], minlength=10) / 200.0, (w ** 2).sum() / w.sum() ** 2
        bo, to, eo = bump(og0, Xo, base_o); bt, tt, et = bump(tg0, Xt, base_t)
        out.append((yl, s_pos.mean() / np.log(2), s_neg.mean() / np.log(2), (s_pos[:, None] > s_neg[None, :2000]).mean(), fpr[0], fpr[1], bo.argmax() == yl, bt.argmax() == yl, abs(bo.argmax() - yl) <= 1, abs(bt.argmax() - yl) <= 1, bo[yl], bt[yl], to[yl] / base_o[yl], tt[yl] / base_t[yl], len(rest)))
    A = np.array(out, float); res[c] = A
    print(f'colour {"BW"[c]}: {len(qs)} query players, {NQ} query games, J = {J} own moves | candidates opp-side even {len(og0)}, target-side even {len(tg0)}  ({time.time() - t0:.0f}s)')
    print(f'  1. identity information per game: mean LLR own other games {A[:, 1].mean():+.2f} bits (median player {np.median(A[:, 1]):+.2f}), other players {A[:, 2].mean():+.2f} bits; AUC {A[:, 3].mean():.3f}; false-positive rate at recall .5 / .2: median {np.median(A[:, 4]):.4f} / {np.median(A[:, 5]):.5f} (10% most distinctive players: {np.quantile(A[:, 4], .1):.5f} / {np.quantile(A[:, 5], .1):.6f})')
    print(f'  2. label of the query player from LR-weighted labels of candidate games: OPPONENT sides exact {A[:, 6].mean():.3f} within-1 {A[:, 8].mean():.3f} | control TARGET sides exact {A[:, 7].mean():.3f} within-1 {A[:, 9].mean():.3f} | log-enrichment at the true label: opp {A[:, 10].mean():+.3f} control {A[:, 11].mean():+.3f} | top-200 share at the true label / base: opp {A[:, 12].mean():.2f} control {A[:, 13].mean():.2f}')
np.savez(f'idlink_J{J}_n{NQ}.npz', b=res[0], w=res[1])
