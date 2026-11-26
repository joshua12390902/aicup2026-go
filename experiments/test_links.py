"""Do several test questions come from the same player? Opening fingerprints (experiments/fp.py) of each question, cosine similarity between
questions of the same file and colour. Calibration on training players: 400 pseudo-questions with the test's size mix where (a) every
player appears once, (b) every player appears twice with disjoint games. Also: do the best-matching test pairs get unusually similar rank
predictions from us?   AICUP_PROC=data_proc/v11 python experiments/test_links.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from common import parse_moves, parse_handicap
from fp import tokens, bag, norm, K, NB
g = np.load(os.path.join(os.environ.get('AICUP_PROC', 'data_proc/v11'), 'games.npz')); player, color, n_moves, ptr, hd = g['player'], g['color'].astype(np.int64), g['n_moves'], g['move_ptr'], g['hd']
mv = np.load(os.path.join(os.environ.get('AICUP_PROC', 'data_proc/v11'), 'moves.npy'), mmap_mode='r'); N = len(player); ar = np.arange(K)
M = np.asarray(mv[np.minimum(ptr[:-1, None] + ar, len(mv) - 1)]).astype(np.int64); M[ar[None] >= n_moves[:, None]] = -1; TOK = tokens(M, color); ok = hd < 2; pid, pinv = np.unique(player, return_inverse=True); P = len(pid)
Gf = bag(pinv[ok], TOK[ok], P); df = np.asarray((Gf > 0).sum(0)).ravel(); idf = np.log((1 + P) / (1 + df)) + 1
cnt = pd.Series(np.arange(N)[ok]).groupby([pinv[ok], color[ok]]).apply(lambda s: s.values); rng = np.random.default_rng(0); SIZES = [5, 10, 15, 20]
def sim_matrix(rows, toks, nq, cols):
    V = norm(bag(rows, toks, nq), idf); S = (V @ V.T).toarray(); np.fill_diagonal(S, -1); S[cols[:, None] != cols[None]] = -1; return S
def simulate(twice):
    cand = [(p, c) for (p, c), ii in cnt.items() if len(ii) >= 45]; pick = [cand[i] for i in rng.choice(len(cand), 200 if twice else 400, replace=False)]; rows, toks, cols, who = [], [], [], []
    for p, c in pick:
        ii = rng.permutation(cnt[(p, c)]); o = 0
        for _ in range(2 if twice else 1):
            n = int(rng.choice(SIZES)); rows += [len(who)] * n; toks.append(TOK[ii[o:o + n]]); o += n; cols.append(c); who.append(p)
    S = sim_matrix(np.array(rows), np.concatenate(toks), len(who), np.array(cols)); who = np.array(who); best = S.argmax(1); return S.max(1), (who[best] == who).mean() if twice else np.nan
A = [simulate(False) for _ in range(5)]; B = [simulate(True) for _ in range(5)]; a = np.concatenate([x[0] for x in A]); b = np.concatenate([x[0] for x in B]); q = lambda x: ' '.join(f'{v:.3f}' for v in np.quantile(x, [.5, .9, .99]))
print(f'best similarity to another question of the same colour (q50 q90 q99): every player once {q(a)} | every player twice {q(b)} (mate found first in {np.mean([x[1] for x in B]):.3f})')
tests = {k: pd.read_csv(f'tests/rank_prediction_test_{k}.csv') for k in ('public', 'private')}; Zs = [np.load(f'submission_{k}_probs.npz', allow_pickle=False) for k in ('rank', 'fixed', 'nsetR', 'nsetF')]; QP = pd.DataFrame(np.mean([z['probs'] for z in Zs], 0), index=Zs[0]['qid'])
th = np.quantile(a, .99)
for name, t in tests.items():
    tm, tc, tq, qc = [], [], [], []
    for qi, (_, r) in enumerate(t.iterrows()):
        qc.append(1 if str(r['color_1']).strip().upper().startswith('W') else 0)
        for k in range(1, int(r['num_games']) + 1):
            s = r[f'sgf_{k}']
            if parse_handicap(s) >= 2: continue
            m = parse_moves(s)[:K].astype(np.int64); tm.append(np.concatenate([m, -np.ones(K - len(m), np.int64)])); tc.append(qc[-1]); tq.append(qi)
    S = sim_matrix(np.array(tq), tokens(np.stack(tm), np.array(tc)), len(t), np.array(qc)); s1 = S.max(1); best = S.argmax(1); E = (QP.loc[t['question_id'].values].values * np.arange(10)).sum(1)
    top = np.argsort(-s1)[:40]; r2 = np.random.default_rng(1); rnd = np.abs(E - E[r2.permutation(len(E))]).mean()
    print(f'{name}: best similarity {q(s1)}; share above the 99% point of "once" {(s1 > th).mean():.3f} (twice: {(b > th).mean():.3f}); |difference of our expected rank| between the 40 best-matching pairs {np.abs(E[top] - E[best[top]]).mean():.2f} against random pairs {rnd:.2f}')
