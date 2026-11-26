"""E29 step 3 (label-free on the test side): do the TEST players' games exist on the opponent side of training games?
For every test question: opening model of the player (first J own moves of the question's colour) -> likelihood-ratio weights on all training opponent sides of that
colour in even games -> weighted histogram of the labels those games are stored under; control = training TARGET sides (certainly other people).
Compared with the same statistics for simulated questions of training players (truth known).  On the test side the only reference is the class our own uploaded blend
(submission_d1q) predicts - no test labels exist here."""
import sys, os, numpy as np, pandas as pd, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src')); os.environ.setdefault('AICUP_PROC', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data_proc/v11'))
from common import parse_moves, LEVELS
t0 = time.time(); z = np.load('own.npz'); OWN, lab, pl, col, hd = z['OWN'].astype(np.int64), z['label'].astype(int), z['player'], z['color'].astype(int), z['hd']
J = int(sys.argv[1]) if len(sys.argv) > 1 else 8; NSIM = int(sys.argv[2]) if len(sys.argv) > 2 else 250; ALPHA = 5.0; r = np.random.default_rng(1); G = len(lab); ar = np.arange(G); Xt = OWN[ar, col, :J]; Xo = OWN[ar, 1 - col, :J]; jj = np.arange(J)[None, :]
P = {}
for c in (0, 1):
    tg = np.flatnonzero(col == c); og = np.flatnonzero(col == 1 - c); pop = np.stack([np.bincount(np.concatenate([Xt[tg, j], Xo[og, j]]), minlength=361) + 1.0 for j in range(J)]); pop /= pop.sum(1, keepdims=True)
    og0 = og[hd[og] == 0]; tg0 = tg[hd[tg] == 0]; P[c] = dict(tg=tg, pop=pop, lpop=np.log(pop), og0=og0, tg0=tg0, bo=np.bincount(lab[og0], minlength=10) / len(og0), bt=np.bincount(lab[tg0], minlength=10) / len(tg0))
def stats(Q, c, excl=None):
    """Q [n, J] own opening moves of colour c -> (log-enrichment vectors for opponent-side and control candidates)."""
    d = P[c]; n = len(Q); T = np.stack([np.log((np.bincount(Q[:, j], minlength=361) + ALPHA * d['pop'][j]) / (n + ALPHA)) - d['lpop'][j] for j in range(J)]); out = []
    for cand, X, base in ((d['og0'], Xo, d['bo']), (d['tg0'], Xt, d['bt'])):
        if excl is not None: cand = cand[pl[cand] != excl]
        s = T[jj, X[cand]].sum(1); w = np.exp(np.minimum(s, 8.0)); h = np.bincount(lab[cand], weights=w, minlength=10) / w.sum(); out.append(np.log(h / base))
    return out
# ---- test questions
rows = []
for f in ('public', 'private'):
    df = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), f'tests/rank_prediction_test_{f}.csv'))
    for _, q in df.iterrows():
        n = int(q['num_games']); c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1; M = []
        for k in range(1, n + 1):
            mv = parse_moves(q[f'sgf_{k}']).astype(np.int64); assert len(mv) >= 2 * J + 2; M.append(mv[c:2 * J:2][:J])
        rows.append((q['question_id'], n, c, np.stack(M)))
sub = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'submission_d1q.csv')).set_index('question_id').pred_rank.map({l: i for i, l in enumerate(LEVELS)})
TE = []
for qid, n, c, Q in rows:
    so, st = stats(Q, c); k = int(sub[qid]); TE.append(np.r_[n, c, k, k, so, st])
TE = np.array(TE, float); print(f'test questions parsed and scored ({time.time() - t0:.0f}s)')
# ---- simulated questions of training players (truth known); reference class = truth, and a noisy stand-in for "predicted class" is not needed for the comparison of opp vs control
SI = []
for c in (0, 1):
    tg = P[c]['tg']; cnt = np.bincount(pl[tg], minlength=pl.max() + 1)
    for n in (5, 10, 15, 20):
        for p in r.choice(np.flatnonzero(cnt >= n), NSIM, replace=False):
            mine = tg[pl[tg] == p]; q = r.choice(mine, n, replace=False); so, st = stats(Xt[q], c, excl=p); k = int(lab[mine[0]]); u = r.random(); kn = k if u < .63 else int(np.clip(k + (1 if r.random() < .5 else -1) * (1 if u < .95 else 2), 0, 9)); SI.append(np.r_[n, c, k, kn, so, st])
SI = np.array(SI, float); print(f'simulated questions scored ({time.time() - t0:.0f}s)')
np.savez(f'test_link_J{J}.npz', TE=TE, SI=SI)
def show(A, name, refcol, ref):
    print(f'{name} (reference class = {ref}):')
    for n in (5, 10, 15, 20, 0):
        a = A[A[:, 0] == n] if n else A; k = a[:, refcol].astype(int); so, st = a[:, 4:14], a[:, 14:24]; i_ = np.arange(len(a)); d = so[i_, k] - st[i_, k]
        print(f'  n={n if n else "all":>3} ({len(a):4d} q): log-enrichment at the reference class: OPP {so[i_, k].mean():+.3f} control {st[i_, k].mean():+.3f} | paired difference {d.mean():+.4f} (se {d.std() / np.sqrt(len(a)):.4f}, z {d.mean() / d.std() * np.sqrt(len(a)):+.1f}) | argmax = reference: opp {(so.argmax(1) == k).mean():.3f} control {(st.argmax(1) == k).mean():.3f}')
show(SI, 'SIMULATED questions of training players', 2, 'true label'); show(SI, 'SIMULATED questions of training players', 3, 'noisy stand-in for a predicted class (63% exact, 32% adjacent)'); show(TE, 'TEST questions', 2, 'class predicted by submission_d1q')
