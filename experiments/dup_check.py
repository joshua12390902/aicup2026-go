"""Do any two test questions come from the same player? Label-free check with the opening fingerprints of experiments/overlap_check.py.
Each question is the TF-IDF bag of its games' opening tokens; statistic = a question's best cosine similarity to any other question.
Calibration on training players: 800 pseudo-questions (200 each of 5/10/15/20 games, one colour each, like the test) from 800 distinct
players give the null ("all different players"); 100 of them get a twin (another disjoint question of the same player, same colour)
to show what a duplicate looks like.   AICUP_PROC=data_proc/v11 python experiments/dup_check.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, scipy.sparse as sp
from common import parse_moves, parse_handicap
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'overlap_check.py')).read()
exec(src[src.index('K = 20'):src.index('g = np.load')])  # K, LENS, NB, canon, roll, tokens
exec(src[src.index('def bag('):src.index('rng = np.random')])  # bag, norm
root = os.environ.get('AICUP_PROC', 'data_proc/v11'); g = np.load(os.path.join(root, 'games.npz')); player, color, n_moves, ptr, hd = g['player'], g['color'].astype(np.int64), g['n_moves'], g['move_ptr'], g['hd']
mv = np.load(os.path.join(root, 'moves.npy'), mmap_mode='r'); N = len(player); ar = np.arange(K)
M = np.asarray(mv[np.minimum(ptr[:-1, None] + ar, len(mv) - 1)]).astype(np.int64); M[ar[None] >= n_moves[:, None]] = -1; TOK = tokens(M, color); ok = hd < 2
pid, pinv = np.unique(player, return_inverse=True); P = len(pid)
df_all = np.asarray((bag(pinv[ok], TOK[ok], P) > 0).sum(0)).ravel(); idf = np.log((1 + P) / (1 + df_all)) + 1  # document frequency over training players
cnt = pd.Series(np.arange(N)[ok]).groupby([pinv[ok], color[ok]]).apply(lambda s: s.values)
rng = np.random.default_rng(0); SIZES = [5, 10, 15, 20]


def simulate(n_twin):
    cand = [(p, c) for (p, c), ii in cnt.items() if len(ii) >= 40]; rng.shuffle(cand); used = set(); Q = []; sizes = np.repeat(SIZES, 200)
    for n in sizes:
        while cand[-1][0] in used: cand.pop()
        p, c = cand.pop(); used.add(p); ii = rng.choice(cnt[(p, c)], n, replace=False); Q.append((p, c, ii))
    twins = []
    for k in rng.choice(len(Q), n_twin, replace=False):
        p, c, ii = Q[k]; rest = np.setdiff1d(cnt[(p, c)], ii); n = int(sizes[rng.integers(len(sizes))]); twins.append((p, c, rng.choice(rest, min(n, len(rest)), replace=False)))
    allq = Q + twins; Tm = bag(np.concatenate([np.full(len(ii), i) for i, (_, _, ii) in enumerate(allq)]), TOK[np.concatenate([ii for _, _, ii in allq])], len(allq))
    S = (norm(Tm, idf) @ norm(Tm, idf).T).toarray(); np.fill_diagonal(S, -1)
    base = S[:len(Q), :len(Q)].max(1)  # null: 800 distinct players, best match among the other 799
    tw = np.array([S[len(Q) + j, :len(Q)].max() for j in range(n_twin)])  # a twin's best match among the 800 (its sibling is there)
    return base, tw


base, tw = simulate(100)
q = lambda x: ' '.join(f'{v:.3f}' for v in np.quantile(x, [.5, .9, .99, .999]))
print(f'simulated, 800 questions of distinct players: best similarity to another question q50/q90/q99/q99.9 = {q(base)}  max {base.max():.3f}')
print(f'simulated twins (same player, disjoint games, same colour), n = 100: {q(tw)}  min {tw.min():.3f}; above the null 99.9% point: {(tw > np.quantile(base, .999)).mean():.2f}, above the null max: {(tw > base.max()).mean():.2f}')
# the test
tests = pd.concat([pd.read_csv(f'tests/rank_prediction_test_{k}.csv') for k in ('public', 'private')]).reset_index(drop=True); tm, tc, tq = [], [], []
for qi, r in tests.iterrows():
    for k in range(1, int(r['num_games']) + 1):
        s = r[f'sgf_{k}']
        if parse_handicap(s) >= 2: continue
        m = parse_moves(s)[:K].astype(np.int64); m = np.concatenate([m, -np.ones(K - len(m), np.int64)]); tm.append(m); tc.append(1 if str(r[f'color_{k}']).strip().upper().startswith('W') else 0); tq.append(qi)
TT = tokens(np.stack(tm), np.array(tc)); tq = np.array(tq); Tm = norm(bag(tq, TT, len(tests)), idf); S = (Tm @ Tm.T).toarray(); np.fill_diagonal(S, -1)
split = tests['question_id'].str.startswith('pub_').values; best = S.max(1); thr = np.quantile(base, .999)
print(f'TEST, 800 questions: best similarity to another question q50/q90/q99/q99.9 = {q(best)}  max {best.max():.3f}')
print(f'  above the simulated-null 99.9% point ({thr:.3f}): {int((best > thr).sum())} questions (null expectation about {800 * 0.001:.1f}); above the null max ({base.max():.3f}): {int((best > base.max()).sum())}')
same = S.copy(); same[split[:, None] != split[None, :]] = -1; cross = S.copy(); cross[split[:, None] == split[None, :]] = -1
print(f'  within the same split: {int((same.max(1) > thr).sum())} above the threshold; across public/private: {int((cross.max(1) > thr).sum())}')
i, j = np.unravel_index(np.argsort(-S, axis=None)[:10:2], S.shape)
print('  top pairs:', [(tests.question_id[a], tests.question_id[b], round(S[a, b], 3)) for a, b in zip(i, j)])
# same-colour pairs only (a duplicate player would appear with the same or the other colour; fingerprints are colour-specific, so only same-colour twins are detectable)
col_q = pd.Series(tc).groupby(tq).first().reindex(range(len(tests))).values
print(f'  questions by colour: black {int((col_q == 0).sum())}, white {int((col_q == 1).sum())}; same-colour pairs above threshold: {int(((S > thr) & (col_q[:, None] == col_q[None, :])).sum() // 2)}')
