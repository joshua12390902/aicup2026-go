"""E29 check 4: are there pairs of TRAINING players that the identity network cannot tell apart (the same account under two player ids)? If so, what is the
relation of their labels?  For every held-out target side (fold 0, network <TAG>_fold0) the two most likely players; per true player p the wrong player q that
most often takes the top-1 from p, and the share of p's games given to q; symmetric check (q's games given to p)."""
import os, sys
import numpy as np, torch, torch.nn as nn
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); TAG = sys.argv[1] if len(sys.argv) > 1 else 't1c'; D = int(sys.argv[2]) if len(sys.argv) > 2 else 256; NL = int(sys.argv[3]) if len(sys.argv) > 3 else 4; L = 40; K = 5; dev = 'cuda'; S_ = 30.; TEMP = 1.25
g = np.load('data_proc/v11/games.npz'); mv = np.load('data_proc/v11/moves.npy', mmap_mode='r'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= L)); fold = (idx.astype(np.int64) * 2654435761 % 1000003) % K; te = np.flatnonzero(fold == 0)
pl = g['player'][idx].astype(np.int64); col = g['color'][idx].astype(np.int64); NP = int(pl.max()) + 1; plab = np.zeros(NP, int); plab[pl] = g['label'][idx].astype(int); ng = np.bincount(pl, minlength=NP)
SEQ = torch.tensor(np.asarray(mv)[(g['move_ptr'][idx[te]][:, None] + np.arange(L)[None, :]).ravel()].reshape(len(te), L).astype(np.int64), device=dev)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.ce = nn.Embedding(361, D); s.pe = nn.Embedding(L, D); s.oe = nn.Embedding(2, D); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), NL); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
    def emb(s, x, c):
        own = ((torch.arange(L, device=x.device)[None, :] % 2) == c[:, None]).long(); h = s.ce(x) + s.pe(torch.arange(L, device=x.device))[None] + s.oe(own)
        h = s.enc(torch.cat([s.cls(c)[:, None], h], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    def logits(s, e): return e @ nn.functional.normalize(s.W, dim=1).T
model = Net().to(dev); model.load_state_dict(torch.load(f'data_proc/exp/idnet/{TAG}_fold0.pt', map_location=dev, weights_only=True)); model.eval(); ct = torch.tensor(col[te], device=dev); T2 = []; P2 = []
with torch.no_grad():
    for b in range(0, len(te), 4096):
        with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(SEQ[b:b + 4096], ct[b:b + 4096]))
        t = torch.topk(torch.softmax(S_ * z.float() / TEMP, 1), 3, 1); T2.append(t.indices.cpu().numpy()); P2.append(t.values.cpu().numpy())
    Wn = nn.functional.normalize(model.W, dim=1); 
T2 = np.concatenate(T2); P2 = np.concatenate(P2); y = pl[te]
# per true player: the most frequent WRONG top-1
import collections
wrong = collections.defaultdict(collections.Counter); nte = np.bincount(y, minlength=NP); right = np.bincount(y[T2[:, 0] == y], minlength=NP)
for yy, t in zip(y, T2[:, 0]):
    if t != yy: wrong[int(yy)][int(t)] += 1
rows = []
for p, c in wrong.items():
    q, n = c.most_common(1)[0]; rows.append((p, q, n / nte[p], right[p] / nte[p], nte[p], plab[p], plab[q], wrong[q][p] / max(nte[q], 1) if q in wrong else 0., ng[p], ng[q]))
R = np.array(rows); share, acc, n_, lp, lq, back = R[:, 2], R[:, 3], R[:, 4], R[:, 5].astype(int), R[:, 6].astype(int), R[:, 7]
big = n_ >= 20; print(f'{TAG}: {len(R)} players with a wrong top-1; players with >= 20 held-out games: {big.sum()}')
for a, b in ((0, .05), (.05, .1), (.1, .2), (.2, .3), (.3, .5), (.5, 1.01)):
    m = big & (share >= a) & (share < b); d = lq[m] - lp[m]
    if m.sum(): print(f'   share of the player\'s games given to ONE other player in [{a}, {b}): {m.sum():5d} players; own top-1 {acc[m].mean():.3f}; label difference (other - own): 0: {np.mean(d == 0):.3f}  +1: {np.mean(d == 1):.3f}  -1: {np.mean(d == -1):.3f}  |d|=2: {np.mean(np.abs(d) == 2):.3f}  |d|>=3: {np.mean(np.abs(d) >= 3):.3f}; the other player gives back {back[m].mean():.3f} of their games; games (own / other) median {np.median(R[m, 8]):.0f} / {np.median(R[m, 9]):.0f}')
# cosine similarity of the class prototypes: nearest other prototype
with torch.no_grad():
    S = Wn @ Wn.T; S.fill_diagonal_(-1); nn_ = S.max(1); sim = nn_.values.cpu().numpy(); nb = nn_.indices.cpu().numpy()
act = ng >= 100; d = plab[nb] - plab
print(f'class prototypes: nearest other prototype, players with >= 100 games ({act.sum()}): cosine quantiles 50/90/99% {np.round(np.quantile(sim[act], [.5, .9, .99]), 3)}')
for a, b in ((-1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .7), (.7, 1.01)):
    m = act & (sim >= a) & (sim < b)
    if m.sum(): print(f'   nearest-prototype cosine in [{a}, {b}): {m.sum():5d} players; label difference 0: {np.mean(d[m] == 0):.3f}  |1|: {np.mean(np.abs(d[m]) == 1):.3f}  |2|: {np.mean(np.abs(d[m]) == 2):.3f}  >=3: {np.mean(np.abs(d[m]) >= 3):.3f}; mutual nearest {np.mean(nb[nb[m]] == np.flatnonzero(m)):.3f}')
