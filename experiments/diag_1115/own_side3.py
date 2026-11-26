"""E29 check 2c: test questions whose OWN side is identified most confidently as one training player - does that player's label agree with our own prediction
(submission_d1q.csv; ~0.75 exact on the harness)? True members would agree about as often as the prediction is right; lookalikes of never-seen players agree 18%
(within one 45%; lookalike.py). Diagnostic only: nothing is written to a submission.   python own_side3.py [TAG=t1c] [D=256] [NL=4]"""
import os, sys
import numpy as np, pandas as pd, torch, torch.nn as nn
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import parse_moves, LEVELS
TAG = sys.argv[1] if len(sys.argv) > 1 else 't1c'; D = int(sys.argv[2]) if len(sys.argv) > 2 else 256; NL = int(sys.argv[3]) if len(sys.argv) > 3 else 4; L = 40; dev = 'cuda'; S_ = 30.; TEMP = 1.25
g = np.load('data_proc/v11/games.npz'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= L)); pln = g['player'][idx].astype(np.int64); NP = int(pln.max()) + 1; plab = np.zeros(NP, int); plab[pln] = g['label'][idx].astype(int); ngames = np.bincount(pln, minlength=NP)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.ce = nn.Embedding(361, D); s.pe = nn.Embedding(L, D); s.oe = nn.Embedding(2, D); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), NL); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
    def emb(s, x, c):
        own = ((torch.arange(L, device=x.device)[None, :] % 2) == c[:, None]).long(); h = s.ce(x) + s.pe(torch.arange(L, device=x.device))[None] + s.oe(own)
        h = s.enc(torch.cat([s.cls(c)[:, None], h], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    def logits(s, e): return e @ nn.functional.normalize(s.W, dim=1).T
model = Net().to(dev); model.load_state_dict(torch.load(f'data_proc/exp/idnet/{TAG}_fold0.pt', map_location=dev, weights_only=True)); model.eval()
pred = pd.read_csv('submission_d1q.csv').set_index('question_id').pred_rank; ix = {l: i for i, l in enumerate(LEVELS)}; rows = []
with torch.no_grad():
    for f in ('public', 'private'):
        df = pd.read_csv(f'tests/rank_prediction_test_{f}.csv')
        for _, q in df.iterrows():
            c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1; n = int(q['num_games']); x = torch.tensor(np.stack([parse_moves(q[f'sgf_{k}']).astype(np.int64)[:L] for k in range(1, n + 1)]), device=dev)
            with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(x, torch.full((n,), c, device=dev)))
            lp = torch.log_softmax(S_ * z.float() / TEMP, 1); s = lp.sum(0); t = torch.topk(s, 2); w = int(t.indices[0]); rows.append((f, n, ix[pred[q['question_id']]], plab[w], ((t.values[0] - t.values[1]) / n).item(), lp.exp()[:, w].mean().item(), (lp.argmax(1) == w).float().mean().item(), ngames[w]))
R = pd.DataFrame(rows, columns=['set', 'n', 'pred', 'wlab', 'margin', 'pw', 'share', 'wgames']); R['d'] = (R.wlab - R.pred).abs()
print(f'{len(R)} test questions; identified training player\'s label = our prediction {np.mean(R.d == 0):.3f}, within one {np.mean(R.d <= 1):.3f}  (never-seen training players vs their TRUE label: 0.185 / 0.446)')
for nm in ('pw', 'margin'):
    v = R[nm].values; qs = np.quantile(v, [0, .5, .75, .9, .95, .98, 1]); print(f'by {nm}:')
    for a, b in zip(qs[:-1], qs[1:]):
        m = (v >= a) & (v <= b); print(f'   [{a:.3f}, {b:.3f}]: {m.sum():4d} questions (public {int((R.set[m] == "public").sum())}); label = prediction {np.mean(R.d[m] == 0):.3f}, within one {np.mean(R.d[m] <= 1):.3f}; mean size {R.n[m].mean():.1f}; winner\'s games {np.median(R.wgames[m]):.0f}')
top = R.sort_values('pw', ascending=False).head(25); print(top[['set', 'n', 'pred', 'wlab', 'margin', 'pw', 'share', 'wgames']].round(3).to_string(index=False))
