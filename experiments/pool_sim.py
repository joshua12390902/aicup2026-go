"""How well could a rank question be linked to a candidate pool of 400 players x 100 games (the layout of the player-identification track)?
Simulated on TRAINING data only (2026-11-11; the real candidate pools are not downloaded, opened or used - whether they may be used for rank
prediction is a rules question for the organisers). Each repetition: 400 training players with >= 125 even / no-komi games; pool = 100 random
games of each; query = 5 / 10 / 15 / 20 OTHER games of one colour (like a rank question). Matcher = cosine of the TF-IDF opening fingerprints of
experiments/overlap_check.py (first 20 plies; no engine, no training). Reports top-1 / top-5 and the exp(-(r - 1)) score by query size.
  AICUP_PROC=data_proc/v11 python experiments/pool_sim.py [REPS=8]"""
import os, sys
import numpy as np, scipy.sparse as sp
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
src = open('experiments/overlap_check.py').read(); exec(src[src.index('K = 20'):src.index('g = np.load')]); exec(src[src.index('def bag('):src.index('rng = np.random')])
root = os.environ.get('AICUP_PROC', 'data_proc/v11'); g = np.load(os.path.join(root, 'games.npz')); mv = np.load(os.path.join(root, 'moves.npy'), mmap_mode='r')
player, color, hd, ptr, nm = g['player'], g['color'].astype(np.int64), g['hd'], g['move_ptr'], g['n_moves']; ok = np.flatnonzero(hd < 2)
by = {}
for i in ok: by.setdefault(int(player[i]), []).append(i)
heavy = [p for p, ii in by.items() if len(ii) >= 125]; print(f'{len(heavy)} players with >= 125 games (of {len(by)})', flush=True)
def fp(keys):
    ar = np.arange(K); M = np.asarray(mv[np.minimum(ptr[keys, None] + ar, len(mv) - 1)]).astype(np.int64); M[ar[None] >= nm[keys][:, None]] = -1; return tokens(M, color[keys])
rng = np.random.default_rng(0); REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 8; res = []
for rep in range(REPS):
    cand = rng.choice(heavy, 400, replace=False); pk, po, qk, qo, qn = [], [], [], [], []
    for j, p in enumerate(cand):
        ii = rng.permutation(by[int(p)]); pool, rest = ii[:100], ii[100:]; n = int(rng.choice([5, 10, 15, 20])); c = int(rng.integers(0, 2)); r_ = rest[color[rest] == c]
        if len(r_) < n: r_ = rest[color[rest] == 1 - c]
        n = min(n, len(r_) // 5 * 5); assert n >= 5
        pk += list(pool); po += [j] * 100; qk += list(r_[:n]); qo += [j] * n; qn.append(n)
    Bp = bag(np.array(po), fp(np.array(pk)), 400); idf = np.log((1 + 400) / (1 + np.asarray((Bp > 0).sum(0)).ravel())) + 1; Bq = bag(np.array(qo), fp(np.array(qk)), 400)
    S = (norm(Bq, idf) @ norm(Bp, idf).T).toarray(); rank = (S > S[np.arange(400), np.arange(400)][:, None]).sum(1) + 1; res.append(np.stack([np.array(qn), rank], 1))
R = np.concatenate(res); n, r = R[:, 0], R[:, 1]; sc = np.where(r <= 5, np.exp(-(r - 1.0)), 0.)
print(f'{len(R)} simulated questions over {REPS} pools: top-1 {np.mean(r == 1):.3f}  top-5 {np.mean(r <= 5):.3f}  score {sc.mean():.3f}  (random: top-1 0.0025)')
for k in (5, 10, 15, 20): m = n == k; print(f'  query of {k:2d} games: questions {m.sum():4d}  top-1 {np.mean(r[m] == 1):.3f}  top-5 {np.mean(r[m] <= 5):.3f}  score {sc[m].mean():.3f}  median rank {int(np.median(r[m]))}')
