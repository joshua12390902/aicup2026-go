"""E29: identification accuracy on unseen target sides by the number of training games of the player (data scaling), by colour and by handicap. Identity network of fold 0."""
import os, sys
import numpy as np, torch, torch.nn as nn
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); TAG = sys.argv[1] if len(sys.argv) > 1 else 't1c'; D = int(sys.argv[2]) if len(sys.argv) > 2 else 256; NL = int(sys.argv[3]) if len(sys.argv) > 3 else 4; L = 40; K = 5; dev = 'cuda'; S_ = 30.; TEMP = 1.25
g = np.load('data_proc/v11/games.npz'); mv = np.load('data_proc/v11/moves.npy', mmap_mode='r'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= L)); fold = (idx.astype(np.int64) * 2654435761 % 1000003) % K; te = np.flatnonzero(fold == 0)
pl = g['player'][idx].astype(np.int64); col = g['color'][idx].astype(np.int64); hd = g['hd'][idx]; NP = int(pl.max()) + 1; ntr = np.bincount(pl[fold != 0], minlength=NP); ntrc = np.stack([np.bincount(pl[(fold != 0) & (col == c)], minlength=NP) for c in (0, 1)], 1)
SEQ = torch.tensor(np.asarray(mv)[(g['move_ptr'][idx[te]][:, None] + np.arange(L)[None, :]).ravel()].reshape(len(te), L).astype(np.int64), device=dev)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.ce = nn.Embedding(361, D); s.pe = nn.Embedding(L, D); s.oe = nn.Embedding(2, D); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), NL); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
    def emb(s, x, c):
        own = ((torch.arange(L, device=x.device)[None, :] % 2) == c[:, None]).long(); h = s.ce(x) + s.pe(torch.arange(L, device=x.device))[None] + s.oe(own)
        h = s.enc(torch.cat([s.cls(c)[:, None], h], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    def logits(s, e): return e @ nn.functional.normalize(s.W, dim=1).T
model = Net().to(dev); model.load_state_dict(torch.load(f'data_proc/exp/idnet/{TAG}_fold0.pt', map_location=dev, weights_only=True)); model.eval(); ct = torch.tensor(col[te], device=dev); top = []; conf = []
with torch.no_grad():
    for b in range(0, len(te), 4096):
        with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(SEQ[b:b + 4096], ct[b:b + 4096]))
        P = torch.softmax(S_ * z.float() / TEMP, 1); m = P.max(1); top.append(m.indices.cpu().numpy()); conf.append(m.values.cpu().numpy())
top = np.concatenate(top); conf = np.concatenate(conf); y = pl[te]; ok = top == y; n = ntr[y]; nc = ntrc[y, col[te]]
print(f'{TAG} fold 0: {len(te)} unseen target sides, top-1 {ok.mean():.3f}; games per player (training folds): median {np.median(ntr[ntr > 0]):.0f}, quartiles {np.percentile(ntr[ntr > 0], [25, 75])}, game-weighted median {np.median(n):.0f}')
print('by the number of training games of the player:')
for a, b in ((0, 20), (20, 40), (40, 70), (70, 100), (100, 150), (150, 250), (250, 400), (400, 5000)):
    m = (n >= a) & (n < b); print(f'   [{a:4d}, {b:4d}): {m.mean():.3f} of the games, {((ntr >= a) & (ntr < b)).sum():5d} players; top-1 {ok[m].mean():.3f}; share with posterior > 0.9: {np.mean(conf[m] > .9):.3f} (of them correct {ok[m & (conf > .9)].mean():.3f})')
print('by the number of training games of the player IN THE SAME COLOUR:')
for a, b in ((0, 10), (10, 20), (20, 35), (35, 50), (50, 75), (75, 125), (125, 200), (200, 5000)):
    m = (nc >= a) & (nc < b); print(f'   [{a:4d}, {b:4d}): {m.mean():.3f} of the games; top-1 {ok[m].mean():.3f}; posterior > 0.9: {np.mean(conf[m] > .9):.3f}')
for c in (0, 1):
    for h in (0, 1): m = (col[te] == c) & (hd[te] == h); print(f'   colour {"BW"[c]} handicap {h}: {m.mean():.3f} of the games, top-1 {ok[m].mean():.3f}')
