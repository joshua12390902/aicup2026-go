"""E29 / L2: opponent-identity channel.  For every game: who is the anonymous OPPONENT?  Posterior over the labelled training players from their opening models
(first J own moves of the opponent's colour, naive Bayes; prior proportional to the player's number of games of that colour; an 'unknown player' with the population
model takes prior mass 1 - Q), collapsed to the class of the identified player.  The player the game is stored under is excluded.  Output: class posterior of the
OPPONENT's label for all training games with handicap <= 1 (rows of own.npz) and for all test games.  No labels of the game's own player are used."""
import sys, os, numpy as np, pandas as pd, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
from common import parse_moves
t0 = time.time(); z = np.load('own.npz'); OWN, lab, pl, col, idx = z['OWN'].astype(np.int64), z['label'].astype(int), z['player'], z['color'].astype(int), z['idx']
J = int(sys.argv[1]) if len(sys.argv) > 1 else 10; ALPHA = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0; Q = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5; TAG = sys.argv[4] if len(sys.argv) > 4 else 'nb'
G = len(lab); ar = np.arange(G); NP = int(pl.max()) + 1; plab = np.zeros(NP, int); plab[pl] = lab; jj = np.arange(J); base = np.bincount(plab, minlength=10) / NP
M = {}
for c in (0, 1):
    tg = np.flatnonzero(col == c); X = OWN[tg, c, :J]; pop = np.stack([np.bincount(X[:, j], minlength=361) + 1.0 for j in range(J)]); pop /= pop.sum(1, keepdims=True); cnt = np.zeros((NP, J, 361), np.float32)
    for j in range(J): np.add.at(cnt[:, j, :], (pl[tg], X[:, j]), 1.0)
    n = cnt[:, 0, :].sum(1); M[c] = (cnt, n, pop, np.log(np.maximum(n, 1e-9) / n.sum()) + np.log(Q))
onehot = np.eye(10)[plab]   # [players, 10]
def post(x, c, excl):
    """x [J] opponent's own opening moves of colour c -> (class posterior of the opponent's label [10], max player posterior, posterior of 'unknown')."""
    cnt, n, pop, lprior = M[c]; px = pop[jj, x]; s = (np.log((cnt[:, jj, x] + ALPHA * px[None, :]) / (n[:, None] + ALPHA)) - np.log(px)[None, :]).sum(1) + lprior; s[n < 5] = -1e9
    if excl >= 0: s[excl] = -1e9
    m = max(s.max(), np.log(1 - Q)); w = np.exp(s - m); u = np.exp(np.log(1 - Q) - m); tot = w.sum() + u; p = (w @ onehot + u * base) / tot; return p, w.max() / tot, u / tot
OUT = np.zeros((G, 12), np.float32)
for g in range(G):
    c = 1 - col[g]; p, mx, un = post(OWN[g, c, :J], c, pl[g]); OUT[g, :10] = p; OUT[g, 10] = mx; OUT[g, 11] = un
    if g % 100000 == 0: print(g, f'({time.time() - t0:.0f}s)', flush=True)
rows = []; keys = []
for f in ('public', 'private'):
    df = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), f'tests/rank_prediction_test_{f}.csv'))
    for _, q in df.iterrows():
        n = int(q['num_games']); c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1
        for k in range(1, n + 1):
            mv = parse_moves(q[f'sgf_{k}']).astype(np.int64); oc = 1 - c; p, mx, un = post(mv[oc:2 * J + oc:2][:J], oc, -1); rows.append(np.r_[p, mx, un]); keys.append(f'{q["question_id"]}#{k}')
TE = np.array(rows, np.float32); np.savez(f'oid_{TAG}.npz', idx=idx, train=OUT, test=TE, test_key=np.array(keys), base=base)
print(f'done ({time.time() - t0:.0f}s): training games {G}, test games {len(TE)}')
hd = z['hd']; ev = hd == 0
for name, A in (('training even games', OUT[ev]), ('training HD1 games', OUT[~ev]), ('test games', TE)):
    print(f'{name:20s} n {len(A):7d} | max player posterior: mean {A[:, 10].mean():.3f}, share > .5 {np.mean(A[:, 10] > .5):.3f}, share > .9 {np.mean(A[:, 10] > .9):.3f} | unknown-player posterior mean {A[:, 11].mean():.3f} | mean max class prob {A[:, :10].max(1).mean():.3f}')
# does the opponent-identity posterior know the label of the game's own player (even games: same rank)?  training games only
p = OUT[ev, :10]; y = lab[ev]; conf = OUT[ev, 10]
print(f'training even games: class of the identified opponent = label of the own player of the game: argmax {np.mean(p.argmax(1) == y):.3f} (base rate of the most common class {base.max():.3f}); log-loss {-np.log(p[np.arange(len(y)), y] + 1e-9).mean():.4f} vs prior {-np.log(base[y]).mean():.4f}')
for a, b in ((0, .2), (.2, .5), (.5, .9), (.9, 1.01)):
    m = (conf >= a) & (conf < b); print(f'   max player posterior in [{a}, {b}): {m.mean():.3f} of games; identified class = own label {np.mean(p[m].argmax(1) == y[m]):.3f}, within one class {np.mean(np.abs(p[m].argmax(1) - y[m]) <= 1):.3f}')
