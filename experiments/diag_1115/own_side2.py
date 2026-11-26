"""E29 check 2: proper null for "is the test player one of the labelled training players?".
An identity network (as experiments/idnet.py t0: 256 wide, 4 layers, first 40 plies) is trained on the target sides of game folds 1-4 of 90% of the players
(players with id % 10 != 0); the other 10% are never seen. Questions (single colour, sizes 5/10/15/20) from the UNSEEN fold-0 games of
  (a) member players  (b) never-seen players (the null: one consistent player who is not in the set)  (c) the test questions' own side.
The share of members among test players is estimated from the tails of the confidence statistics.  No rank labels are used.
  python own_side2.py [EPOCHS=12]"""
import os, sys, math, time
import numpy as np, pandas as pd, torch, torch.nn as nn
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import parse_moves
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 12; D = 256; NL = 4; L = 40; K = 5; dev = 'cuda'; S_ = 30.; M_ = .2; BS = 2048; torch.manual_seed(0); t0 = time.time()
g = np.load('data_proc/v11/games.npz'); mv = np.load('data_proc/v11/moves.npy', mmap_mode='r'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= L)); G = len(idx)
SEQ = torch.tensor(np.asarray(mv)[(g['move_ptr'][idx][:, None] + np.arange(L)[None, :]).ravel()].reshape(G, L).astype(np.int64), device=dev)
pln = g['player'][idx].astype(np.int64); coln = g['color'][idx].astype(np.int64); pl = torch.tensor(pln, device=dev); col = torch.tensor(coln, device=dev); NP = int(pln.max()) + 1
fold = (idx.astype(np.int64) * 2654435761 % 1000003) % K; member = (pln % 10) != 0; tr = torch.tensor(np.flatnonzero((fold != 0) & member), device=dev)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.ce = nn.Embedding(361, D); s.pe = nn.Embedding(L, D); s.oe = nn.Embedding(2, D); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), NL); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
    def emb(s, x, c):
        own = ((torch.arange(L, device=x.device)[None, :] % 2) == c[:, None]).long(); h = s.ce(x) + s.pe(torch.arange(L, device=x.device))[None] + s.oe(own)
        h = s.enc(torch.cat([s.cls(c)[:, None], h], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    def logits(s, e): return e @ nn.functional.normalize(s.W, dim=1).T
model = Net().to(dev); opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.05); steps = EPOCHS * (len(tr) // BS); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.1)
mask = torch.tensor(np.where(np.arange(NP) % 10 == 0, -1e9, 0.).astype(np.float32), device=dev)   # never-seen players are not candidates
for ep in range(EPOCHS):
    perm = torch.randperm(len(tr), device=dev); tot = 0.
    for b in range(len(tr) // BS):
        ii = tr[perm[b * BS:(b + 1) * BS]]; model.train()
        with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(SEQ[ii], col[ii]))
        y = pl[ii]; z = S_ * (z.float() - M_ * nn.functional.one_hot(y, NP)) + mask[None]; loss = nn.functional.cross_entropy(z, y); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step(); tot += loss.item()
    print(f'epoch {ep + 1}/{EPOCHS} loss {tot / (len(tr) // BS):.3f} ({time.time() - t0:.0f}s)', flush=True)
torch.save(model.state_dict(), 'data_proc/exp/idnet/heldout10_fold0.pt'); model.eval()
@torch.no_grad()
def logp(x, c, temp, bs=4096):
    out = []
    for b in range(0, len(x), bs):
        with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(x[b:b + bs], c[b:b + bs]))
        out.append(torch.log_softmax(S_ * z.float() / temp + mask[None], 1))
    return torch.cat(out)
te_m = torch.tensor(np.flatnonzero((fold == 0) & member), device=dev); best = (1e9, 1.)
for t in (.8, 1., 1.25, 1.5, 2.):
    nll = -logp(SEQ[te_m[:50000]], col[te_m[:50000]], t).gather(1, pl[te_m[:50000], None]).mean().item(); best = min(best, (nll, t))
TEMP = best[1]; lp_ = logp(SEQ[te_m[:50000]], col[te_m[:50000]], TEMP); print(f'temperature {TEMP} (NLL {best[0]:.3f}); unseen games of member players: top-1 {(lp_.argmax(1) == pl[te_m[:50000]]).float().mean().item():.3f}', flush=True)
def stats(LP):
    P = LP.exp(); Pm = P.mean(0); s = LP.sum(0); t = torch.topk(s, 2); top1 = LP.argmax(1); cnt = torch.bincount(top1, minlength=NP).max().item() / len(LP)
    return Pm.max().item(), ((t.values[0] - t.values[1]) / len(LP)).item(), cnt, P[:, t.indices[0]].mean().item(), int(t.indices[0])
def questions(sel, n, m, r):   # m questions of n unseen games of one player and colour among the rows sel
    order = sel[np.lexsort((coln[sel], pln[sel]))]; b = np.flatnonzero(np.r_[True, (pln[order][1:] != pln[order][:-1]) | (coln[order][1:] != coln[order][:-1]), True]); grp = [order[b[i]:b[i + 1]] for i in range(len(b) - 1) if b[i + 1] - b[i] >= n]
    out = []
    for j in r.choice(len(grp), min(m, len(grp)), replace=False):
        ii = torch.tensor(r.choice(grp[j], n, replace=False), device=dev); a = stats(logp(SEQ[ii], col[ii], TEMP)); out.append(a[:4] + (int(a[4] == pln[grp[j][0]]),))
    return np.array(out)
r = np.random.default_rng(0); R = {}
for n in (5, 10, 15, 20):
    R['member', n] = questions(np.flatnonzero((fold == 0) & member), n, 600, r); R['unseen', n] = questions(np.flatnonzero((fold == 0) & ~member), n, 600, r)
rows = {5: [], 10: [], 15: [], 20: []}; sets = {5: [], 10: [], 15: [], 20: []}
for f in ('public', 'private'):
    df = pd.read_csv(f'tests/rank_prediction_test_{f}.csv')
    for _, q in df.iterrows():
        c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1; n = int(q['num_games'])
        x = torch.tensor(np.stack([parse_moves(q[f'sgf_{k}']).astype(np.int64)[:L] for k in range(1, n + 1)]), device=dev); cc = torch.full((n,), c, device=dev); rows[n].append(stats(logp(x, cc, TEMP))[:4]); sets[n].append(f)
qq = lambda v: np.round(np.quantile(v, [.1, .25, .5, .75, .9, .97]), 3); names = ['mean posterior max', 'margin per game', 'share of games with the same top-1', 'mean posterior of the product winner']
for n in (5, 10, 15, 20):
    T = np.array(rows[n]); print(f'--- n={n}: members {len(R["member", n])} questions (identified correctly {R["member", n][:, 4].mean():.3f}), never-seen players {len(R["unseen", n])}, test {len(T)}')
    for j, nm in enumerate(names): print(f'   {nm:38s} members {qq(R["member", n][:, j])} | never seen {qq(R["unseen", n][:, j])} | TEST own side {qq(T[:, j])}')
print('--- share of members among the test players, from tail shares: f = (test - null) / (members - null)')
for j, nm in enumerate(names):
    for qn in (.9, .97, .99):
        est = []
        for n in (5, 10, 15, 20):
            T = np.array(rows[n])[:, j]; thr = np.quantile(R['unseen', n][:, j], qn); a, b, c = np.mean(R['member', n][:, j] > thr), np.mean(R['unseen', n][:, j] > thr), np.mean(T > thr); est.append((c - b) / max(a - b, 1e-9))
        print(f'   {nm:38s} threshold = {qn:.2f} quantile of the null: f by size {np.round(est, 3)}  mean {np.mean(est):+.3f}')
np.savez('data_proc/exp/diag_own_side2.npz', **{f'{a}_{n}': v for (a, n), v in R.items()}, **{f'test_{n}': np.array(v) for n, v in rows.items()})
