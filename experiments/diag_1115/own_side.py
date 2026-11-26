"""E29 check: is the test player (the question's OWN side) one of the 8,007 labelled training players?
The identity network of fold 0 (experiments/idnet2.py, weights data_proc/exp/idnet/<TAG>_fold0.pt) scores the own side of every test game; the per-game player
posteriors of a question are combined (mean posterior, and product = naive Bayes). Positive control: questions made of UNSEEN (fold 0) games of training players,
same sizes and single colour. No labels are used or predicted here; only the distribution of the identification confidence is compared.
  python own_side.py [TAG=t1c] [D=256] [NL=4]"""
import os, sys, math
import numpy as np, pandas as pd, torch, torch.nn as nn
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import parse_moves
TAG = sys.argv[1] if len(sys.argv) > 1 else 't1c'; D = int(sys.argv[2]) if len(sys.argv) > 2 else 256; NL = int(sys.argv[3]) if len(sys.argv) > 3 else 4; L = 40; K = 5; dev = 'cuda'; S_ = 30.; TEMP = 1.25
g = np.load('data_proc/v11/games.npz'); mv = np.load('data_proc/v11/moves.npy', mmap_mode='r'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= L)); G = len(idx)
fold = (idx.astype(np.int64) * 2654435761 % 1000003) % K; te = np.flatnonzero(fold == 0); pl = g['player'][idx].astype(np.int64); col = g['color'][idx].astype(np.int64); NP = int(pl.max()) + 1
SEQ = torch.tensor(np.asarray(mv)[(g['move_ptr'][idx[te]][:, None] + np.arange(L)[None, :]).ravel()].reshape(len(te), L).astype(np.int64), device=dev); ptk = pl[te]; ctk = col[te]
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.ce = nn.Embedding(361, D); s.pe = nn.Embedding(L, D); s.oe = nn.Embedding(2, D); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), NL); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
    def emb(s, x, c):
        own = ((torch.arange(L, device=x.device)[None, :] % 2) == c[:, None]).long(); h = s.ce(x) + s.pe(torch.arange(L, device=x.device))[None] + s.oe(own)
        h = s.enc(torch.cat([s.cls(c)[:, None], h], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    def logits(s, e): return e @ nn.functional.normalize(s.W, dim=1).T
model = Net().to(dev); model.load_state_dict(torch.load(f'data_proc/exp/idnet/{TAG}_fold0.pt', map_location=dev, weights_only=True)); model.eval()
@torch.no_grad()
def logp(x, c, bs=4096):
    out = []
    for b in range(0, len(x), bs):
        with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(x[b:b + bs], c[b:b + bs]))
        out.append(torch.log_softmax(S_ * z.float() / TEMP, 1))
    return torch.cat(out)
def stats(LP):   # LP [n, players] of one question -> (max of the mean posterior, max of the product posterior, margin of the summed log-posterior between the best two players per game)
    P = LP.exp().mean(0); s = LP.sum(0); t = torch.topk(s, 2).values; return P.max().item(), torch.softmax(s, 0).max().item(), ((t[0] - t[1]) / len(LP)).item(), int(s.argmax())
# test questions: own side
rows = []
for f in ('public', 'private'):
    df = pd.read_csv(f'tests/rank_prediction_test_{f}.csv')
    for _, q in df.iterrows():
        c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1; n = int(q['num_games'])
        x = torch.tensor(np.stack([parse_moves(q[f'sgf_{k}']).astype(np.int64)[:L] for k in range(1, n + 1)]), device=dev); cc = torch.full((n,), c, device=dev)
        a = stats(logp(x, cc)); b = stats(logp(x, 1 - cc)); rows.append((f, n, c) + a[:3] + b[:3])
T = pd.DataFrame(rows, columns=['set', 'n', 'col', 'own_mean', 'own_prod', 'own_margin', 'opp_mean', 'opp_prod', 'opp_margin'])
# positive control: unseen games of training players, single colour, same sizes
r = np.random.default_rng(0); ctl = []; order = np.lexsort((ctk, ptk)); bounds = np.flatnonzero(np.r_[True, (ptk[order][1:] != ptk[order][:-1]) | (ctk[order][1:] != ctk[order][:-1]), True])
groups = [order[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
for n in (5, 10, 15, 20):
    cand = [gr for gr in groups if len(gr) >= n]; sel = r.choice(len(cand), min(400, len(cand)), replace=False)
    for j in sel:
        ii = r.choice(cand[j], n, replace=False); x = SEQ[torch.tensor(ii, device=dev)]; cc = torch.tensor(ctk[ii], device=dev); a = stats(logp(x, cc)); ctl.append((n, a[0], a[1], a[2], int(a[3] == ptk[ii[0]])))
C = pd.DataFrame(ctl, columns=['n', 'mean', 'prod', 'margin', 'correct'])
q = lambda v: np.round(np.quantile(v, [.1, .25, .5, .75, .9]), 3)
print(f'identity network {TAG} (fold 0). Quantiles 10/25/50/75/90% of the identification confidence of a question')
for n in (5, 10, 15, 20):
    c_ = C[C.n == n]; t_ = T[T.n == n]
    print(f'n={n}: CONTROL (training players, unseen games; {len(c_)} questions): identified correctly {c_.correct.mean():.3f}; mean posterior max {q(c_["mean"])}; product posterior max {q(c_["prod"])}; margin/game {q(c_["margin"])}')
    print(f'       TEST own side ({len(t_)} questions): mean posterior max {q(t_["own_mean"])}; product posterior max {q(t_["own_prod"])}; margin/game {q(t_["own_margin"])}')
    print(f'       TEST opponent side (different players per game; reference for "not one player"): mean posterior max {q(t_["opp_mean"])}; product posterior max {q(t_["opp_prod"])}; margin/game {q(t_["opp_margin"])}')
for thr in (.2, .3, .5):
    print(f'share of questions with mean posterior max > {thr}: control {np.mean(C["mean"] > thr):.3f} | test own side {np.mean(T.own_mean > thr):.3f} (public {np.mean(T.own_mean[T.set == "public"] > thr):.3f}, private {np.mean(T.own_mean[T.set == "private"] > thr):.3f}) | test opponent side {np.mean(T.opp_mean > thr):.3f}')
T.to_pickle('data_proc/exp/diag_own_side_test.pkl')
