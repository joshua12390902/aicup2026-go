"""E29 check 2b: for players the identity network has NEVER seen (id % 10 == 0; network heldout10_fold0), does the label of the training player they are
identified as (the "lookalike") say anything about their own label, by identification confidence?  Questions: single colour, n games of the player (any fold: the
network never saw any of their games). Reference: label agreement expected by chance for the same own-label distribution."""
import os, sys
import numpy as np, torch, torch.nn as nn
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); D = 256; NL = 4; L = 40; K = 5; dev = 'cuda'; S_ = 30.; TEMP = 1.25
g = np.load('data_proc/v11/games.npz'); mv = np.load('data_proc/v11/moves.npy', mmap_mode='r'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= L)); pln = g['player'][idx].astype(np.int64); coln = g['color'][idx].astype(np.int64); lab = g['label'][idx].astype(int); NP = int(pln.max()) + 1
sel = np.flatnonzero(pln % 10 == 0); SEQ = torch.tensor(np.asarray(mv)[(g['move_ptr'][idx[sel]][:, None] + np.arange(L)[None, :]).ravel()].reshape(len(sel), L).astype(np.int64), device=dev); ps = pln[sel]; cs = coln[sel]; ys = lab[sel]
plab = np.zeros(NP, int); plab[pln] = lab
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.ce = nn.Embedding(361, D); s.pe = nn.Embedding(L, D); s.oe = nn.Embedding(2, D); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), NL); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
    def emb(s, x, c):
        own = ((torch.arange(L, device=x.device)[None, :] % 2) == c[:, None]).long(); h = s.ce(x) + s.pe(torch.arange(L, device=x.device))[None] + s.oe(own)
        h = s.enc(torch.cat([s.cls(c)[:, None], h], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    def logits(s, e): return e @ nn.functional.normalize(s.W, dim=1).T
model = Net().to(dev); model.load_state_dict(torch.load('data_proc/exp/idnet/heldout10_fold0.pt', map_location=dev, weights_only=True)); model.eval(); mask = torch.tensor(np.where(np.arange(NP) % 10 == 0, -1e9, 0.).astype(np.float32), device=dev)
LP = []
with torch.no_grad():
    ct = torch.tensor(cs, device=dev)
    for b in range(0, len(sel), 4096):
        with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(SEQ[b:b + 4096], ct[b:b + 4096]))
        LP.append(torch.log_softmax(S_ * z.float() / TEMP + mask[None], 1))
LP = torch.cat(LP); order = np.lexsort((cs, ps)); b = np.flatnonzero(np.r_[True, (ps[order][1:] != ps[order][:-1]) | (cs[order][1:] != cs[order][:-1]), True]); r = np.random.default_rng(0); rows = []
onehot = torch.tensor(np.eye(10, dtype=np.float32)[plab], device=dev)
for n in (5, 10, 15, 20):
    grp = [order[b[i]:b[i + 1]] for i in range(len(b) - 1) if b[i + 1] - b[i] >= n]
    for gi in grp:
        for _ in range(3):
            ii = torch.tensor(r.choice(gi, n, replace=False), device=dev); lp = LP[ii]; s = lp.sum(0); t = torch.topk(s, 2); w = int(t.indices[0]); P = lp.exp()
            cls_post = (torch.softmax(s, 0) @ onehot).cpu().numpy(); rows.append((n, ys[gi[0]], plab[w], ((t.values[0] - t.values[1]) / n).item(), P[:, w].mean().item(), int(cls_post.argmax())))
R = np.array(rows); n_, y, lw, mar, pw, cp = R[:, 0], R[:, 1].astype(int), R[:, 2].astype(int), R[:, 3], R[:, 4], R[:, 5].astype(int)
base = np.bincount(plab[np.arange(NP) % 10 != 0], minlength=10) / (np.arange(NP) % 10 != 0).sum(); ch = np.mean(base[y]); ch1 = np.mean([base[max(0, v - 1):v + 2].sum() for v in y])
print(f'{len(R)} questions of {len(np.unique(ps))} never-seen players; lookalike label = own label {np.mean(lw == y):.3f} (chance {ch:.3f}); within one {np.mean(np.abs(lw - y) <= 1):.3f} (chance {ch1:.3f})')
for nm, v in (('mean posterior of the product winner', pw), ('margin per game', mar)):
    qs = np.quantile(v, [0, .5, .75, .9, .95, .98, .99, 1]); print(f'by {nm}:')
    for a, b_ in zip(qs[:-1], qs[1:]):
        m = (v >= a) & (v <= b_); print(f'   [{a:.3f}, {b_:.3f}]: {m.sum():5d} questions; lookalike label = own {np.mean(lw[m] == y[m]):.3f}, within one {np.mean(np.abs(lw[m] - y[m]) <= 1):.3f}; mean size {n_[m].mean():.1f}')
for n in (5, 10, 15, 20):
    m = (n_ == n) & (pw >= np.quantile(pw, .95)); print(f'   n={n}: top 5% by winner posterior: {m.sum()} questions, label = own {np.mean(lw[m] == y[m]):.3f}, within one {np.mean(np.abs(lw[m] - y[m]) <= 1):.3f}')
