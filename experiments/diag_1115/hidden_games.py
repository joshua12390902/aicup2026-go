"""E29 check 3: are other games of the TEST players stored in the training files, with the test player as the anonymous opponent?
Network: data_proc/exp/idnet/heldout10_fold0.pt (own_side2.py; never saw the players with id % 10 == 0; game fold 0 unseen).
Query = one player's n single-colour games -> prototype (mean embedding of the player's side). Gallery = the OPPONENT sides of all training games in which the
opponent has the query's colour. Reference gallery = the TARGET sides of the same colour of other players (certainly not the query player).
  (i) never-seen training players: their other games do sit in the gallery (PLAN 2026-11-15 (1)) - positive control
  (ii) test players
Statistics per query: mean of the top-k cosine similarities in the gallery minus the same in the reference gallery; and the agreement of the retrieved games'
storing-player labels with the query's label (training: true label; test: the label predicted by submission_d1q.csv - only as a proxy for this diagnostic).
  python hidden_games.py"""
import os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import parse_moves, LEVELS
D = 256; NL = 4; L = 40; K = 5; dev = 'cuda'; t0 = time.time()
g = np.load('data_proc/v11/games.npz'); mv = np.load('data_proc/v11/moves.npy', mmap_mode='r'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= L)); G = len(idx)
SEQ = torch.tensor(np.asarray(mv)[(g['move_ptr'][idx][:, None] + np.arange(L)[None, :]).ravel()].reshape(G, L).astype(np.int64), device=dev)
pln = g['player'][idx].astype(np.int64); coln = g['color'][idx].astype(np.int64); lab = g['label'][idx].astype(int); hdn = g['hd'][idx].astype(int); NP = int(pln.max()) + 1; fold = (idx.astype(np.int64) * 2654435761 % 1000003) % K; member = (pln % 10) != 0
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.ce = nn.Embedding(361, D); s.pe = nn.Embedding(L, D); s.oe = nn.Embedding(2, D); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), NL); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
    def emb(s, x, c):
        own = ((torch.arange(L, device=x.device)[None, :] % 2) == c[:, None]).long(); h = s.ce(x) + s.pe(torch.arange(L, device=x.device))[None] + s.oe(own)
        h = s.enc(torch.cat([s.cls(c)[:, None], h], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
model = Net().to(dev); model.load_state_dict(torch.load('data_proc/exp/idnet/heldout10_fold0.pt', map_location=dev, weights_only=True)); model.eval()
@torch.no_grad()
def embed(x, c, bs=8192):
    out = []
    for b in range(0, len(x), bs):
        with torch.autocast('cuda', dtype=torch.bfloat16): out.append(model.emb(x[b:b + bs], c[b:b + bs]).float())
    return torch.cat(out)
col = torch.tensor(coln, device=dev); E_t = embed(SEQ, col); E_o = embed(SEQ, 1 - col); print(f'embeddings of {G} target and opponent sides ({time.time() - t0:.0f}s)', flush=True)
plt_ = torch.tensor(pln, device=dev); KS = (1, 5, 20, 50)
def query(proto, c, hd_ok, excl_player=-1):   # proto [D] normalised; colour c of the query player
    out = {}
    for name, E, sidecol in (('opp', E_o, 1 - col), ('tgt', E_t, col)):
        m = (sidecol == c) & hd_ok
        if name == 'tgt' and excl_player >= 0: m = m & (plt_ != excl_player)
        if name == 'opp' and excl_player >= 0: m = m & (plt_ != excl_player)   # a player is never their own opponent; harmless
        ii = torch.nonzero(m)[:, 0]; s = E[ii] @ proto; t = torch.topk(s, max(KS)); out[name] = (t.values.cpu().numpy(), ii[t.indices].cpu().numpy())
    return out
hd_all = torch.ones(G, dtype=torch.bool, device=dev); r = np.random.default_rng(0); res = []
# (i) never-seen training players and (i') member players (for scale): questions from fold-0 games
for kind, sel in (('never-seen', np.flatnonzero((fold == 0) & ~member)), ('member', np.flatnonzero((fold == 0) & member))):
    order = sel[np.lexsort((coln[sel], pln[sel]))]; b = np.flatnonzero(np.r_[True, (pln[order][1:] != pln[order][:-1]) | (coln[order][1:] != coln[order][:-1]), True])
    for n in (5, 10, 15, 20):
        grp = [order[b[i]:b[i + 1]] for i in range(len(b) - 1) if b[i + 1] - b[i] >= n]
        for j in r.choice(len(grp), min(250, len(grp)), replace=False):
            ii = r.choice(grp[j], n, replace=False); p = int(pln[ii[0]]); c = int(coln[ii[0]]); proto = nn.functional.normalize(E_t[torch.tensor(ii, device=dev)].mean(0), dim=0); q = query(proto, c, hd_all, p)
            y = lab[ii[0]]; lo = lab[q['opp'][1]]; lt = lab[q['tgt'][1]]
            res.append((kind, n, y) + tuple(q['opp'][0][:k].mean() - q['tgt'][0][:k].mean() for k in KS) + tuple(np.mean(np.abs(lo[:k] - y) <= 1) for k in KS) + tuple(np.mean(np.abs(lt[:k] - y) <= 1) for k in KS) + (q['opp'][0][0], q['tgt'][0][0]))
# (ii) test questions
pred = pd.read_csv('submission_d1q.csv').set_index('question_id').pred_rank; ix = {l: i for i, l in enumerate(LEVELS)}
for f in ('public', 'private'):
    df = pd.read_csv(f'tests/rank_prediction_test_{f}.csv')
    for _, qq in df.iterrows():
        c = 0 if str(qq['color_1']).strip().upper().startswith('B') else 1; n = int(qq['num_games'])
        x = torch.tensor(np.stack([parse_moves(qq[f'sgf_{k}']).astype(np.int64)[:L] for k in range(1, n + 1)]), device=dev); proto = nn.functional.normalize(embed(x, torch.full((n,), c, device=dev)).mean(0), dim=0); q = query(proto, c, hd_all)
        y = ix[pred[qq['question_id']]]; lo = lab[q['opp'][1]]; lt = lab[q['tgt'][1]]
        res.append(('test-' + f, n, y) + tuple(q['opp'][0][:k].mean() - q['tgt'][0][:k].mean() for k in KS) + tuple(np.mean(np.abs(lo[:k] - y) <= 1) for k in KS) + tuple(np.mean(np.abs(lt[:k] - y) <= 1) for k in KS) + (q['opp'][0][0], q['tgt'][0][0]))
R = pd.DataFrame(res, columns=['kind', 'n', 'y'] + [f'd{k}' for k in KS] + [f'ao{k}' for k in KS] + [f'at{k}' for k in KS] + ['top_opp', 'top_tgt']); R.to_pickle('data_proc/exp/diag_hidden_games.pkl')
print('top-k similarity in the opponent-side gallery minus the reference (target sides of other players), and label agreement (within one class) of the retrieved games')
for n in (5, 10, 15, 20):
    for kind in ('never-seen', 'member', 'test-public', 'test-private'):
        a = R[(R.kind == kind) & (R.n == n)]
        print(f'  n={n:2d} {kind:13s} ({len(a):3d}): top-1 sim opp {a.top_opp.mean():.3f} tgt {a.top_tgt.mean():.3f} | excess top-1 {a.d1.mean():+.4f} top-5 {a.d5.mean():+.4f} top-20 {a.d20.mean():+.4f} top-50 {a.d50.mean():+.4f} (se {a.d5.std() / np.sqrt(len(a)):.4f}) | label within one: opp gallery top-1 {a.ao1.mean():.3f} top-5 {a.ao5.mean():.3f} top-20 {a.ao20.mean():.3f} top-50 {a.ao50.mean():.3f}; reference top-1 {a.at1.mean():.3f} top-5 {a.at5.mean():.3f} top-20 {a.at20.mean():.3f} top-50 {a.at50.mean():.3f}')
