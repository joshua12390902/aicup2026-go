"""Load KataGo's human SL checkpoint (b18c384nbt-humanv0.ckpt, KataGo Neural Network License) with KataGo's own python code,
run a few test-game positions through it and report: config, parameter count, played-move probability (sanity), trunk feature shape,
forward and forward+backward throughput on the GPU. Cost estimate for fine-tuning the trunk on our rank labels."""
import sys, time, re, datetime, numpy as np, pandas as pd, torch
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'external/katago_src/python'))
from katago.game.board import Board
from katago.game.gamestate import GameState
from katago.game.features import Features
from katago.train.model_pytorch import ExtraOutputs
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')); from hsl import build, meta_row, RULES as rules
dev = torch.device('cuda'); torch.cuda.set_per_process_memory_fraction(0.22)  # v6 (paused) and KataGo hold the rest
model, cfg = build(dev)
print('config keys', sorted(cfg.keys())); print('metadata_encoder', cfg.get('metadata_encoder')); print('params %.1fM' % (sum(p.numel() for p in model.parameters()) / 1e6))
feat = Features(cfg, 19)
d = pd.read_csv(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tests/rank_prediction_test_public.csv'), nrows=1)
B, G, played = [], [], []
for k in (1, 2):
    sgf = d.loc[0, f'sgf_{k}']; mv = re.findall(r';([BW])\[([a-s]{0,2})\]', sgf); gs = GameState(19, rules)
    for c, p in mv[:60]:
        pla = Board.BLACK if c == 'B' else Board.WHITE; loc = Board.PASS_LOC if p == '' else gs.board.loc(ord(p[0]) - 97, ord(p[1]) - 97)
        b, g = gs.get_input_features(feat); B.append(b[0]); G.append(g[0]); played.append(feat.loc_to_tensor_pos(loc, gs.board)); gs.play(pla, loc)
X = torch.from_numpy(np.stack(B)).to(dev); Gl = torch.from_numpy(np.stack(G)).to(dev); played = np.asarray(played); print('positions', X.shape, Gl.shape)
# metadata: human players, ranks unknown, rated unknown, time control unknown, date 1970, source 0
row = meta_row(None); M = torch.from_numpy(np.tile(row, (len(X), 1))).to(dev)
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    eo = ExtraOutputs(['trunk_after_block17']); out = model(X, Gl, input_meta=M, extra_outputs=eo)
print('outputs:', type(out), len(out) if hasattr(out, '__len__') else '')
for i, o in enumerate(out if isinstance(out, (tuple, list)) else [out]):
    print(' ', i, type(o).__name__, [tuple(t.shape) for t in o] if isinstance(o, (tuple, list)) else tuple(o.shape))
print('extra:', {k: tuple(v.shape) for k, v in eo.returned.items()}); print('GPU mem after forward %.2f GB' % (torch.cuda.max_memory_allocated() / 2**30))
pol = out[0][0] if isinstance(out[0], (tuple, list)) else out[0]; pol = pol.float()
pol = pol[:, 0, :] if pol.ndim == 3 else pol; pr = torch.softmax(pol, 1).cpu().numpy(); pp = pr[np.arange(len(played)), played]
print(f'played-move prob: mean {pp.mean():.3f}, top1 rate {(pr.argmax(1) == played).mean():.3f} (humanSL on an unknown-rank player)')
# ranks: thermometer of 34 levels per player; try a few ranks to see the likelihood shift (invRank: larger = weaker? check source)
for r in (1, 5, 9, 13, 18, 24, 29):  # 9d, 5d, 1d, 4k, 9k, 15k, 20k
    M2 = torch.from_numpy(np.tile(meta_row(r), (len(X), 1))).to(dev)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): o2 = model(X, Gl, input_meta=M2)
    p2 = o2[0][0] if isinstance(o2[0], (tuple, list)) else o2[0]; p2 = p2.float(); p2 = p2[:, 0, :] if p2.ndim == 3 else p2
    q = torch.log_softmax(p2, 1).cpu().numpy()[np.arange(len(played)), played]; print(f'  inverseRank {r:2d}: mean log p(played) {q.mean():.3f}')
# throughput
xb = X[:64].repeat(2, 1, 1, 1); gb = Gl[:64].repeat(2, 1); mb = M[:64].repeat(2, 1); torch.cuda.synchronize(); t = time.time()
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    for _ in range(5): model(xb, gb, input_meta=mb)
torch.cuda.synchronize(); print(f'forward {5 * len(xb) / (time.time() - t):.0f} pos/s (batch {len(xb)}, GPU shared with KataGo + paused v6)')
xb, gb, mb = xb[:32], gb[:32], mb[:32]; model.train(); opt = torch.optim.SGD(model.parameters(), lr=1e-5); torch.cuda.synchronize(); t = time.time()
cap = {}; h = model.blocks[-1].register_forward_hook(lambda m, i, o: cap.__setitem__('trunk', o))  # extra_outputs are detached; a hook keeps the graph
for _ in range(3):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        model(xb, gb, input_meta=mb); loss = cap['trunk'].float().mean()
    opt.zero_grad(); loss.backward(); opt.step()
h.remove()
torch.cuda.synchronize(); print(f'forward+backward {3 * len(xb) / (time.time() - t):.0f} pos/s; GPU max mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GB')
