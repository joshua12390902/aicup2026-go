"""Are the test players among the 8,007 training players? Label-free test with opening fingerprints.
Token = (colour of the player, first L plies of the game in canonical board orientation), L in 4..20; a player is the TF-IDF bag of the tokens
of their games, a question the bag of its games; cosine similarity. Calibration on training data: games of one colour held out from a
player as a pseudo-question (sizes 5/10/15/20), matched against all players with the true one present (rest of their games) or removed.
The 800 test questions are then placed between the two distributions.   AICUP_PROC=data_proc/v11 python experiments/overlap_check.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, scipy.sparse as sp
from common import parse_moves, parse_handicap
K = 20; LENS = [4, 6, 8, 10, 12, 16, 20]; NB = 16777213
def canon(m, K_=None):
    K_ = m.shape[1] if K_ is None else K_; r, c = m // 19, m % 19; S = []
    for t in range(8):
        rr, cc = (18 - r if t & 1 else r), (18 - c if t & 2 else c)
        if t & 4: rr, cc = cc, rr
        v = rr * 19 + cc; v[m < 0] = 400; S.append(v)
    S = np.stack(S); G = m.shape[0]; alive = np.ones((8, G), bool)
    for t in range(K_):
        v = np.where(alive, S[:, :, t], 10 ** 6); alive &= S[:, :, t] == v.min(0)
    return S[alive.argmax(0), np.arange(G)]
def roll(A, lens, tag, col):
    h = np.full(len(A), np.uint64(tag * 7919 + 13)); out = []
    for t in range(A.shape[1]):
        h = h * np.uint64(1000003) + A[:, t].astype(np.uint64) + np.uint64(1)
        if t + 1 in lens: out.append(((h ^ (np.uint64(t + 1) << np.uint64(56)) ^ (col.astype(np.uint64) << np.uint64(62))) % np.uint64(NB)).astype(np.int64))
    return out
def tokens(M, col):
    """Opening fingerprints of each game: canonical prefixes (both players), absolute prefixes, the player's own first moves (absolute and
    canonical), and (opponent move, own reply) pairs of the first own moves."""
    R = np.where(M < 0, 400, M); G = len(M); idx = np.arange(6)[None] * 2 + col[:, None]; own = R[np.arange(G)[:, None], idx]; prev = np.where(idx - 1 >= 0, R[np.arange(G)[:, None], np.maximum(idx - 1, 0)], 401)
    out = roll(canon(M), LENS, 1, col) + roll(R, [2, 3, 4, 6, 8], 2, col) + roll(own, [1, 2, 3, 4, 5, 6], 3, col) + roll(canon(np.where(own == 400, -1, own)), [2, 3, 4, 5, 6], 4, col)
    for j in range(6): out.append((((prev[:, j].astype(np.uint64) * np.uint64(977) + own[:, j].astype(np.uint64)) * np.uint64(31) + np.uint64(j) + np.uint64(5 << 20)) ^ (col.astype(np.uint64) << np.uint64(62))) % np.uint64(NB))
    return np.stack([o.astype(np.int64) for o in out], 1)
g = np.load(os.path.join(os.environ.get('AICUP_PROC', 'data_proc/v11'), 'games.npz')); player, color, n_moves, ptr, hd = g['player'], g['color'].astype(np.int64), g['n_moves'], g['move_ptr'], g['hd']
mv = np.load(os.path.join(os.environ.get('AICUP_PROC', 'data_proc/v11'), 'moves.npy'), mmap_mode='r'); N = len(player); ar = np.arange(K)
M = np.asarray(mv[np.minimum(ptr[:-1, None] + ar, len(mv) - 1)]).astype(np.int64); M[ar[None] >= n_moves[:, None]] = -1; TOK = tokens(M, color); ok = hd < 2
pid, pinv = np.unique(player, return_inverse=True); P = len(pid); print(N, 'training games,', P, 'players,', int(ok.sum()), 'games used (handicap >= 2 left out)', flush=True)
def bag(rows, toks, nrows):
    A = sp.csr_matrix((np.ones(toks.size), (np.repeat(rows, toks.shape[1]), toks.ravel())), shape=(nrows, NB)); A.sum_duplicates(); A.data = 1 + np.log(A.data); return A
def norm(A, idf):
    A = A.multiply(idf).tocsr(); n = np.sqrt(A.multiply(A).sum(1)).A1; n[n == 0] = 1; return sp.diags(1 / n) @ A
rng = np.random.default_rng(0); cnt = pd.Series(np.arange(N)[ok]).groupby([pinv[ok], color[ok]]).apply(lambda s: s.values)
def stats(S, true=None):
    o = np.sort(S, 1); s1, s2 = o[:, -1], o[:, -2]; r = dict(s1=s1, ratio=s1 / np.maximum(s2, 1e-9))
    if true is not None: r['top1'] = (S.argmax(1) == true).mean()
    return r
# test questions
tests = pd.concat([pd.read_csv(f'tests/rank_prediction_test_{k}.csv') for k in ('public', 'private')]); TQ = {5: [], 10: [], 15: [], 20: []}; tm, tc, tq = [], [], []
for qi, (_, r) in enumerate(tests.iterrows()):
    for k in range(1, int(r['num_games']) + 1):
        s = r[f'sgf_{k}']
        if parse_handicap(s) >= 2: continue
        m = parse_moves(s)[:K].astype(np.int64); m = np.concatenate([m, -np.ones(K - len(m), np.int64)]); tm.append(m); tc.append(1 if str(r[f'color_{k}']).strip().upper().startswith('W') else 0); tq.append(qi)
TT = tokens(np.stack(tm), np.array(tc)); tq = np.array(tq); qn = tests['num_games'].values
ALL = []; plab = pd.Series(g['label']).groupby(pinv).first().values.astype(int); import json
Zs = [np.load(f'submission_{k}_probs.npz', allow_pickle=False) for k in ('rank', 'fixed', 'nsetR', 'nsetF')]; QP = pd.DataFrame(np.mean([z['probs'] for z in Zs], 0), index=Zs[0]['qid']).loc[tests['question_id'].values].values; AG = []
for n in (5, 10, 15, 20):
    cand = [(p, c) for (p, c), ii in cnt.items() if len(ii) >= n + 10]; pick = [cand[i] for i in rng.choice(len(cand), min(1500, len(cand)), replace=False)]
    held = np.zeros(N, bool); Q = []
    for p, c in pick:
        ii = rng.choice(cnt[(p, c)], n, replace=False); held[ii] = True; Q.append((p, ii))
    use = ok & ~held; Gm = bag(pinv[use], TOK[use], P); df = np.asarray((Gm > 0).sum(0)).ravel(); idf = np.log((1 + P) / (1 + df)) + 1; Gn = norm(Gm, idf)
    Qm = bag(np.repeat(np.arange(len(Q)), n), TOK[np.concatenate([ii for _, ii in Q])], len(Q)); S = (norm(Qm, idf) @ Gn.T).toarray(); true = np.array([p for p, _ in Q])
    pres = stats(S, true); S2 = S.copy(); S2[np.arange(len(Q)), true] = -1; absn = stats(S2)
    # the test questions of this size against the full gallery (all training games)
    Gf = bag(pinv[ok], TOK[ok], P); dff = np.asarray((Gf > 0).sum(0)).ravel(); idff = np.log((1 + P) / (1 + dff)) + 1; qs = np.flatnonzero(qn == n); remap = {q: i for i, q in enumerate(qs)}; sel = np.isin(tq, qs)
    Tm = bag(np.array([remap[q] for q in tq[sel]]), TT[sel], len(qs)); ST = (norm(Tm, idff) @ norm(Gf, idff).T).toarray(); te = stats(ST)
    o = np.argsort(-S, 1)[:, :5]; o2 = np.argsort(-S2, 1)[:, :5]; yq = plab[true]; eq = lambda oo: (plab[oo] == yq[:, None]).mean(0)
    ot = np.argsort(-ST, 1)[:, :5]; soft = QP[qs][np.arange(len(qs))[:, None], plab[ot]].mean(0); hit = (o[:, 0] == true).mean(); AG.append((n, eq(o), eq(o2), soft, hit, QP[qs].max(1).mean()))
    print(f'  label of match k = true label (simulated): present {np.round(eq(o), 3).tolist()} | removed {np.round(eq(o2), 3).tolist()}   TEST our probability at the label of match k: {np.round(soft, 3).tolist()}')
    th1 = np.quantile(absn['s1'], .99); thr = np.quantile(absn['ratio'], .99); q = lambda x: ' '.join(f'{v:.3f}' for v in np.quantile(x, [.5, .9, .99]))
    print(f'\nquestions of {n} games ({len(Q)} simulated, {len(qs)} test): true player found first in {pres["top1"]:.3f} of the simulated questions', flush=True)
    print(f'  best similarity   q50 q90 q99: player present {q(pres["s1"])} | player removed {q(absn["s1"])} | TEST {q(te["s1"])}')
    print(f'  best / second     q50 q90 q99: player present {q(pres["ratio"])} | player removed {q(absn["ratio"])} | TEST {q(te["ratio"])}')
    for nm in ('s1', 'ratio'):
        a, b, c = (np.log(x[nm]) for x in (pres, absn, te)); f = (c.mean() - b.mean()) / (a.mean() - b.mean()); se = c.std() / np.sqrt(len(c)) / abs(a.mean() - b.mean()); ALL.append((nm, n, f, se))
        print(f'  mean log {nm:5s}: present {a.mean():+.4f} removed {b.mean():+.4f} TEST {c.mean():+.4f} (se {c.std() / np.sqrt(len(c)):.4f})  -> share of test players that look present {f:+.2f} +- {se:.2f}')
    print(f'  above the 99% point of "removed": similarity present {(pres["s1"] > th1).mean():.3f}, TEST {(te["s1"] > th1).mean():.3f} | ratio present {(pres["ratio"] > thr).mean():.3f}, TEST {(te["ratio"] > thr).mean():.3f}   (about 0.010 if the test players are not in the training set)')
for nm in ('s1', 'ratio'):
    r = [(f, se) for m, n, f, se in ALL if m == nm]; w = np.array([1 / se ** 2 for _, se in r]); print(f'pooled over sizes, {nm}: share of test players that look present {np.sum(w * np.array([f for f, _ in r])) / w.sum():+.3f} +- {w.sum() ** -.5:.3f}')
print('\nlabel agreement, pooled over sizes: uplift of match 1 over matches 2..5')
pr = np.mean([a[1][0] - a[1][1:].mean() for a in AG]); rm = np.mean([a[2][0] - a[2][1:].mean() for a in AG]); te = np.mean([a[3][0] - a[3][1:].mean() for a in AG]); print(f'  simulated (hard label equality): present {pr:+.3f}, removed {rm:+.3f};  TEST (our probability mass): {te:+.4f};  test baseline mass at matches 2..5 {np.mean([a[3][1:].mean() for a in AG]):.3f}, mean top probability {np.mean([a[5] for a in AG]):.3f}')
