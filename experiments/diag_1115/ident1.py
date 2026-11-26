"""E29 step 5: single-game identification of a player among all 8,007 labelled players (the 'who is the opponent?' direction).
Every player gets an opening model per colour (first J own moves, naive Bayes, from all their stored games of that colour except the held-out one).
A held-out game side is scored under all players: rank of the true player, and what the labels of the top-ranked players say about the true player's label."""
import sys, numpy as np, time
t0 = time.time(); z = np.load('own.npz'); OWN, lab, pl, col = z['OWN'].astype(np.int64), z['label'].astype(int), z['player'], z['color'].astype(int)
J = int(sys.argv[1]) if len(sys.argv) > 1 else 10; ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0; NT = 3000; r = np.random.default_rng(3); G = len(lab); ar = np.arange(G); Xt = OWN[ar, col, :J]; NP = int(pl.max()) + 1
plab = np.zeros(NP, int); plab[pl] = lab
for c in (0, 1):
    tg = np.flatnonzero(col == c); pop = np.stack([np.bincount(Xt[tg, j], minlength=361) + 1.0 for j in range(J)]); pop /= pop.sum(1, keepdims=True)
    cnt = np.zeros((NP, J, 361), np.float32)
    for j in range(J): np.add.at(cnt[:, j, :], (pl[tg], Xt[tg, j]), 1.0)
    n = cnt[:, 0, :].sum(1); test = r.choice(tg[n[pl[tg]] >= 30], NT, replace=False)
    ranks = []; top1lab = []; topklab = []; conf = []
    for g in test:
        p = pl[g]; x = Xt[g]; cc = cnt[:, np.arange(J), x].copy(); nn = n.copy(); cc[p] -= 1; nn[p] -= 1   # leave the held-out game out of its own player's model
        s = (np.log((cc + ALPHA * pop[np.arange(J), x][None, :]) / (nn[:, None] + ALPHA)) - np.log(pop[np.arange(J), x])[None, :]).sum(1); s[n < 10] = -1e9
        o = np.argsort(-s); ranks.append(int(np.flatnonzero(o == p)[0]) + 1); top1lab.append(plab[o[0]] == plab[p]); w = np.exp(s[o[:50]] - s[o[0]]); topklab.append((np.bincount(plab[o[:50]], weights=w, minlength=10) / w.sum())[plab[p]]); conf.append(s[o[0]] - s[o[1]])
    ranks = np.array(ranks); conf = np.array(conf); top1lab = np.array(top1lab); hi = conf >= np.quantile(conf, .9)
    print(f'colour {"BW"[c]}: {NT} held-out games, {int((n >= 10).sum())} candidate players, J = {J}: true player ranked 1st {np.mean(ranks == 1):.3f}, top-5 {np.mean(ranks <= 5):.3f}, top-50 {np.mean(ranks <= 50):.3f}, median rank {int(np.median(ranks))} | label of the top-1 player = true label {top1lab.mean():.3f} (chance about 0.12) | 10% most confident games: true player 1st {np.mean(ranks[hi] == 1):.3f}, top-1 label right {top1lab[hi].mean():.3f}  ({time.time() - t0:.0f}s)', flush=True)
