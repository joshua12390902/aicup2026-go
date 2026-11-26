"""E29 step 4: a model-free test for hidden games of a player on the OPPONENT side of training games.
Signature = the player's most frequent tuple of first-k own moves (absolute coordinates) in the question's colour, used in at least half of the question's games.
C_o = number of training opponent sides (that colour, HD <= 1, stored under OTHER players) with exactly this tuple; C_t = the same count among training TARGET sides of
other players (certainly not this player).  Without hidden games C_o / N_o = C_t / N_t; hidden games of the player add to C_o only.  Excess = C_o - C_t * N_o / N_t.
Training players (simulated questions) vs test questions."""
import sys, os, numpy as np, pandas as pd, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
from common import parse_moves
t0 = time.time(); z = np.load('own.npz'); OWN, lab, pl, col, hd = z['OWN'].astype(np.int64), z['label'].astype(int), z['player'], z['color'].astype(int), z['hd']
G = len(lab); ar = np.arange(G); r = np.random.default_rng(2); KS = (3, 4, 5, 6)
def code(X, k): return (X[:, :k] * (361 ** np.arange(k))[None, :]).sum(1)   # tuple of the first k own moves -> one integer
IDX = {}
for c in (0, 1):
    tg = np.flatnonzero(col == c); og = np.flatnonzero(col == 1 - c)
    for k in KS:
        ct = code(OWN[tg, c], k); co = code(OWN[og, c], k); ot = np.argsort(ct, kind='stable'); oo = np.argsort(co, kind='stable')
        IDX[(c, k)] = dict(ct=ct[ot], pt=pl[tg][ot], co=co[oo], po=pl[og][oo], lo=lab[og][oo], Nt=len(tg), No=len(og))
def counts(c, k, sig, excl):
    d = IDX[(c, k)]; a, b = np.searchsorted(d['ct'], [sig, sig + 1]); Ct = (d['pt'][a:b] != excl).sum() if excl is not None else b - a
    a2, b2 = np.searchsorted(d['co'], [sig, sig + 1]); m = (d['po'][a2:b2] != excl) if excl is not None else np.ones(b2 - a2, bool); return int(Ct), int(m.sum()), d['lo'][a2:b2][m]
def probe(Q, c, excl, n):
    out = []
    for k in KS:
        cq = code(Q, k); u, cn = np.unique(cq, return_counts=True); i = cn.argmax()
        if cn[i] < max(3, 0.5 * n): out.append((np.nan,) * 4); continue
        Ct, Co, lo = counts(c, k, int(u[i]), excl); d = IDX[(c, k)]; rho = d['No'] / d['Nt']; out.append((Co - rho * Ct, Co + rho * rho * Ct, Ct, Co))
    return np.array(out)
SI = []; TE = []
for c in (0, 1):
    tg = np.flatnonzero(col == c); cnt = np.bincount(pl[tg], minlength=pl.max() + 1)
    for n in (5, 10, 15, 20):
        for p in r.choice(np.flatnonzero(cnt >= n), 400, replace=False):
            mine = tg[pl[tg] == p]; q = r.choice(mine, n, replace=False); SI.append(np.r_[n, c, probe(OWN[q, c], c, p, n).ravel()])
for f in ('public', 'private'):
    df = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), f'tests/rank_prediction_test_{f}.csv'))
    for _, q in df.iterrows():
        n = int(q['num_games']); c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1; Q = np.stack([parse_moves(q[f'sgf_{k}']).astype(np.int64)[c:24:2][:12] for k in range(1, n + 1)]); TE.append(np.r_[n, c, probe(Q, c, None, n).ravel()])
SI, TE = np.array(SI), np.array(TE); np.savez('excess.npz', SI=SI, TE=TE); print(f'done ({time.time() - t0:.0f}s)')
for name, A in (('SIMULATED questions of training players', SI), ('TEST questions', TE)):
    print(name)
    for j, k in enumerate(KS):
        E, V, Ct, Co = (A[:, 2 + 4 * j + i] for i in range(4)); m = np.isfinite(E)
        print(f'  first {k} own moves: usable {m.sum():4d} of {len(A)} | mean matches on target sides of others {Ct[m].mean():8.1f}, on opponent sides {Co[m].mean():8.1f} | mean excess {E[m].mean():+7.2f} | pooled z {E[m].sum() / np.sqrt(V[m].sum()):+6.1f} | median excess {np.median(E[m]):+.1f} | share with excess > 2 sd {(E[m] > 2 * np.sqrt(V[m])).mean():.3f} | by size ' + ' '.join(f'n{s}: {E[m & (A[:, 0] == s)].mean():+.1f}' for s in (5, 10, 15, 20)))
