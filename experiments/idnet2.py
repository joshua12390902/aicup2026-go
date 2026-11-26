"""E29 (2026-11-15): player-identity network - which labelled training player is the anonymous OPPONENT of a game?
Input: the first L plies of a game (absolute coordinates) with a marker on the moves of the side to identify and that side's colour. A small Transformer encoder,
cosine classifier over the 8,007 labelled players (CosFace margin), trained on the TARGET sides of the training games (the player a game is stored under).
Cross-fitted by GAME (K folds): the opponent side of a game is only ever scored by a network that has not seen that game, as for test games (except that the network has seen other games of the same pair of players stored under the opponent; see idnet3.py).
No rank labels are used for training; ranks enter only when the identified player's class is read off.
Output data_proc/exp/idnet/oid_<TAG>.npz: for every training game with handicap <= 1 (row order of games.npz, 'idx') and every test game the class posterior of the
identified opponent (10), the largest player posterior, and the entropy-based confidence; plus held-out identification accuracy.
  python experiments/idnet2.py TAG [L=40] [EPOCHS=12] [FOLDS=5] [ONLYFOLD=-1]
v2 (2026-11-15): the softmax temperature is fitted on the unseen TARGET sides of each fold (NLL); a prior over players is estimated by EM on the opponent sides
(mixture weights, 3 iterations); the 5 most likely players and their posteriors are saved; PSEUDO=<oid file of an earlier round> PSEUDO_MIN=0.9 adds the opponent
sides that the earlier round identified with at least that posterior as extra training examples (self-training: the opponent sides are unlabelled games of the same
labelled players). Env: ID_D (256), ID_LAYERS (4), ID_BS (2048), ID_SEED (0; another seed = an independent network for ensembles)."""
import os, sys, time, math
import numpy as np, pandas as pd, torch, torch.nn as nn
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import parse_moves
TAG = sys.argv[1]; L = int(sys.argv[2]) if len(sys.argv) > 2 else 40; EPOCHS = int(sys.argv[3]) if len(sys.argv) > 3 else 12; K = int(sys.argv[4]) if len(sys.argv) > 4 else 5; ONLY = int(sys.argv[5]) if len(sys.argv) > 5 else -1
D = int(os.environ.get('ID_D', '256')); NL = int(os.environ.get('ID_LAYERS', '4')); BS = int(os.environ.get('ID_BS', '2048')); PSEUDO = os.environ.get('PSEUDO', ''); PMIN = float(os.environ.get('PSEUDO_MIN', '0.9')); S_, M_ = 30.0, 0.2; dev = 'cuda'; t0 = time.time(); OUT = 'data_proc/exp/idnet'; torch.manual_seed(int(os.environ.get('ID_SEED', '0')))
g = np.load('data_proc/v11/games.npz'); mv = np.load('data_proc/v11/moves.npy', mmap_mode='r'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= L)); G = len(idx)
SEQ = torch.tensor(np.asarray(mv)[(g['move_ptr'][idx][:, None] + np.arange(L)[None, :]).ravel()].reshape(G, L).astype(np.int64), device=dev)
pl = torch.tensor(g['player'][idx].astype(np.int64), device=dev); col = torch.tensor(g['color'][idx].astype(np.int64), device=dev); lab = g['label'][idx].astype(int); NP = int(pl.max()) + 1
plab = np.zeros(NP, int); plab[g['player'][idx]] = lab; onehot = torch.tensor(np.eye(10, dtype=np.float32)[plab], device=dev); fold = torch.tensor((idx.astype(np.int64) * 2654435761 % 1000003) % K, device=dev)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.ce = nn.Embedding(361, D); s.pe = nn.Embedding(L, D); s.oe = nn.Embedding(2, D); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), NL); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
    def emb(s, x, c):   # x [B, L] coordinates, c [B] colour of the side to identify (0 = Black: its moves are the even plies)
        own = ((torch.arange(L, device=x.device)[None, :] % 2) == c[:, None]).long(); h = s.ce(x) + s.pe(torch.arange(L, device=x.device))[None] + s.oe(own)
        h = s.enc(torch.cat([s.cls(c)[:, None], h], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    def logits(s, e): return e @ nn.functional.normalize(s.W, dim=1).T
def run(tr, model, tc, ty):   # tr game rows, tc colour of the side to identify, ty player
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=.05); steps = EPOCHS * (len(tr) // BS); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=.1); it = 0
    for ep in range(EPOCHS):
        perm = torch.randperm(len(tr), device=dev); tot = 0.
        for b in range(len(tr) // BS):
            jj_ = perm[b * BS:(b + 1) * BS]; ii = tr[jj_]; model.train()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                z = model.logits(model.emb(SEQ[ii], tc[jj_]))
            z = z.float(); y = ty[jj_]; z = S_ * (z - M_ * nn.functional.one_hot(y, NP)); loss = nn.functional.cross_entropy(z, y); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step(); tot += loss.item(); it += 1
        print(f'    epoch {ep + 1}/{EPOCHS} loss {tot / (len(tr) // BS):.3f}  ({time.time() - t0:.0f}s)', flush=True)
@torch.no_grad()
def player_probs(model, x, c, excl=None, bs=8192, temp=1.0, lprior=None):
    model.eval(); P = []
    for b in range(0, len(x), bs):
        with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(x[b:b + bs], c[b:b + bs]))
        z = S_ * z.float() / temp
        if lprior is not None: z = z + lprior[None, :]
        if excl is not None: z.scatter_(1, excl[b:b + bs, None], -1e9)
        P.append(torch.softmax(z, 1))
    return torch.cat(P)
def fit_temp(model, x, c, y):   # temperature by NLL on unseen target sides
    best = (1e9, 1.0)
    for t in (0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0):
        nll = -torch.log(player_probs(model, x, c, temp=t).gather(1, y[:, None]) + 1e-12).mean().item()
        if nll < best[0]: best = (nll, t)
    return best[1], best[0]
def em_prior(model, x, c, excl, temp, iters=3):   # mixture weights over players on a set of opponent sides
    lp = torch.zeros(NP, device=dev)
    for _ in range(iters): w = player_probs(model, x, c, excl=excl, temp=temp, lprior=lp).mean(0); lp = torch.log(w * NP + 1e-4).clamp(-6, 6)
    return lp
def summarise(P):   # [B, players] -> [B, 12]: class posterior of the identified player, largest player posterior, normalised entropy
    return torch.cat([P @ onehot, P.max(1, keepdim=True).values, (-(P * torch.log(P + 1e-12)).sum(1, keepdim=True)) / math.log(NP)], 1).cpu().numpy()
rows = []; keys = []
for f in ('public', 'private'):
    df = pd.read_csv(f'tests/rank_prediction_test_{f}.csv')
    for _, q in df.iterrows():
        c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1
        for k in range(1, int(q['num_games']) + 1): rows.append((parse_moves(q[f'sgf_{k}']).astype(np.int64)[:L], 1 - c)); keys.append(f'{q["question_id"]}#{k}')
TX = torch.tensor(np.stack([r_[0] for r_ in rows]), device=dev); TC = torch.tensor(np.array([r_[1] for r_ in rows]), device=dev)
TRAIN = np.zeros((G, 12), np.float32); TEST = np.zeros((len(rows), 12), np.float32); TOPI = np.zeros((G, 5), np.int32); TOPP = np.zeros((G, 5), np.float32); TTOP = np.zeros((len(rows), NP), np.float32); acc = []; nf = 0
if PSEUDO:
    po = np.load(PSEUDO); assert (po['idx'] == idx).all(); psel = torch.tensor(np.flatnonzero(po['topp'][:, 0] >= PMIN), device=dev); pply = torch.tensor(po['topi'][:, 0].astype(np.int64), device=dev)[psel]; print(f'self-training: {len(psel)} opponent sides with posterior >= {PMIN} from {PSEUDO}', flush=True)
for k in range(K):
    if ONLY >= 0 and k != ONLY: continue
    tr = torch.nonzero(fold != k)[:, 0]; te = torch.nonzero(fold == k)[:, 0]; model = Net().to(dev); tc, ty = col[tr], pl[tr]
    if PSEUDO:   # confidently identified opponent sides of games OUTSIDE this fold (their fold-k games stay unseen)
        m_ = fold[psel] != k; tr = torch.cat([tr, psel[m_]]); tc = torch.cat([tc, 1 - col[psel[m_]]]); ty = torch.cat([ty, pply[m_]])
    print(f'fold {k}: train {len(tr)} sides, held-out games {len(te)}', flush=True); run(tr, model, tc, ty); temp, nll = fit_temp(model, SEQ[te], col[te], pl[te]); lp = em_prior(model, SEQ[te], 1 - col[te], pl[te], temp); print(f'  temperature {temp} (NLL {nll:.3f})', flush=True)
    Pt = player_probs(model, SEQ[te], col[te], temp=temp); top = Pt.topk(5, 1).indices; y = pl[te]; a1 = (top[:, 0] == y).float().mean().item(); a5 = (top == y[:, None]).any(1).float().mean().item()
    cb = (col[te] == 0); conf = Pt.max(1).values; hi = conf >= conf.quantile(.9); acc.append((a1, a5, (top[cb, 0] == y[cb]).float().mean().item(), (top[~cb, 0] == y[~cb]).float().mean().item(), (top[hi, 0] == y[hi]).float().mean().item()))
    print(f'  held-out TARGET sides (closed set, {NP} players): top-1 {a1:.3f} top-5 {a5:.3f} | as Black {acc[-1][2]:.3f} as White {acc[-1][3]:.3f} | 10% most confident {acc[-1][4]:.3f}  ({time.time() - t0:.0f}s)', flush=True)
    Po = player_probs(model, SEQ[te], 1 - col[te], excl=pl[te], temp=temp, lprior=lp); tk_ = Po.topk(5, 1); ten = te.cpu().numpy(); TRAIN[ten] = summarise(Po); TOPI[ten] = tk_.indices.cpu().numpy(); TOPP[ten] = tk_.values.cpu().numpy()
    Pq = player_probs(model, TX, TC, temp=temp, lprior=lp); TEST += summarise(Pq); TTOP += Pq.cpu().numpy(); nf += 1; del Po, Pq
    torch.save(model.state_dict(), f'{OUT}/{TAG}_fold{k}.pt')
TEST /= max(nf, 1); TTOP /= max(nf, 1); tti = np.argsort(-TTOP, 1)[:, :5]; np.savez(f'{OUT}/oid_{TAG}{"" if ONLY < 0 else "_f" + str(ONLY)}.npz', idx=idx, train=TRAIN, test=TEST, test_key=np.array(keys), base=np.bincount(plab, minlength=10) / NP, fold=fold.cpu().numpy(), acc=np.array(acc), topi=TOPI, topp=TOPP, test_topi=tti.astype(np.int32), test_topp=np.take_along_axis(TTOP, tti, 1), plab=plab)
print(f'done ({time.time() - t0:.0f}s): mean held-out top-1 {np.mean([a[0] for a in acc]):.3f}', flush=True)
ev = (g['hd'][idx] == 0) & ((fold.cpu().numpy() == ONLY) if ONLY >= 0 else True); p = TRAIN[ev, :10]; yv = lab[ev]; conf = TRAIN[ev, 10]
print(f'training even games (opponent sides, unseen games): class of the identified opponent = label of the game\'s own player {np.mean(p.argmax(1) == yv):.3f}; log-loss {-np.log(p[np.arange(len(yv)), yv] + 1e-9).mean():.4f}')
for a, b in ((0, .2), (.2, .5), (.5, .9), (.9, 1.01)):
    m = (conf >= a) & (conf < b); print(f'   max player posterior in [{a}, {b}): {m.mean():.3f} of games; identified class = own label {np.mean(p[m].argmax(1) == yv[m]):.3f}, within one {np.mean(np.abs(p[m].argmax(1) - yv[m]) <= 1):.3f}')
print(f'test games: max player posterior mean {TEST[:, 10].mean():.3f}, share > .5 {np.mean(TEST[:, 10] > .5):.3f}, > .9 {np.mean(TEST[:, 10] > .9):.3f} | training opponent sides: mean {TRAIN[ev, 10].mean():.3f}, share > .5 {np.mean(TRAIN[ev, 10] > .5):.3f}, > .9 {np.mean(TRAIN[ev, 10] > .9):.3f}')
