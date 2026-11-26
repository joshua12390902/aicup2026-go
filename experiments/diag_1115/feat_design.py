"""E29: which summary of the identity posterior should the channel see?  Opponent sides of the game-fold-0 games, identity network <TAG>_fold0; the own-label
LightGBM is cross-fitted over the player folds (as experiments/oid_stack.py); per-game log-loss gain over the prior for several feature sets.
  python feat_design.py [TAG=t1c] [D=256] [NL=4]"""
import os, sys, math, time
import numpy as np, torch, torch.nn as nn, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); TAG = sys.argv[1] if len(sys.argv) > 1 else 't1c'; D = int(sys.argv[2]) if len(sys.argv) > 2 else 256; NL = int(sys.argv[3]) if len(sys.argv) > 3 else 4; L = 40; K = 5; dev = 'cuda'; S_ = 30.; t0 = time.time()
g = np.load('data_proc/v11/games.npz'); mv = np.load('data_proc/v11/moves.npy', mmap_mode='r'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= L)); fold_g = (idx.astype(np.int64) * 2654435761 % 1000003) % K; te = np.flatnonzero(fold_g == 0)
pl = g['player'][idx].astype(np.int64); col = g['color'][idx].astype(np.int64); lab = g['label'][idx].astype(int); hd = g['hd'][idx].astype(np.float32); NP = int(pl.max()) + 1; plab = np.zeros(NP, int); plab[pl] = lab; ngam = np.bincount(pl[fold_g != 0], minlength=NP)
SEQ = torch.tensor(np.asarray(mv)[(g['move_ptr'][idx[te]][:, None] + np.arange(L)[None, :]).ravel()].reshape(len(te), L).astype(np.int64), device=dev); onehot = torch.tensor(np.eye(10, dtype=np.float32)[plab], device=dev)
class Net(nn.Module):
    def __init__(s):
        super().__init__(); s.ce = nn.Embedding(361, D); s.pe = nn.Embedding(L, D); s.oe = nn.Embedding(2, D); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, 0.1, batch_first=True, norm_first=True), NL); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
    def emb(s, x, c):
        own = ((torch.arange(L, device=x.device)[None, :] % 2) == c[:, None]).long(); h = s.ce(x) + s.pe(torch.arange(L, device=x.device))[None] + s.oe(own)
        h = s.enc(torch.cat([s.cls(c)[:, None], h], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    def logits(s, e): return e @ nn.functional.normalize(s.W, dim=1).T
model = Net().to(dev); model.load_state_dict(torch.load(f'data_proc/exp/idnet/{TAG}_fold0.pt', map_location=dev, weights_only=True)); model.eval(); co = torch.tensor(1 - col[te], device=dev); ex = torch.tensor(pl[te], device=dev)
F = {k: [] for k in ('T1.0', 'T1.25', 'T0.7', 'T2.0', 'top')}
with torch.no_grad():
    for b in range(0, len(te), 4096):
        with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(SEQ[b:b + 4096], co[b:b + 4096]))
        z = S_ * z.float(); z.scatter_(1, ex[b:b + 4096, None], -1e9)
        for T in (1.0, 1.25, 0.7, 2.0):
            P = torch.softmax(z / T, 1); F[f'T{T}'].append(torch.cat([P @ onehot, P.max(1, keepdim=True).values, (-(P * torch.log(P + 1e-12)).sum(1, keepdim=True)) / math.log(NP)], 1).cpu().numpy())
        P = torch.softmax(z, 1); t = torch.topk(P, 3, 1); ti = t.indices.cpu().numpy(); F['top'].append(np.c_[plab[ti], t.values.cpu().numpy(), np.log1p(ngam[ti]), (z.topk(2, 1).values[:, 0] - z.topk(2, 1).values[:, 1]).cpu().numpy()])
F = {k: np.concatenate(v) for k, v in F.items()}; print(f'features ready ({time.time() - t0:.0f}s)', flush=True)
zf = np.load('runs/cv_ABD2d0_v5/oof.npz'); pf = np.full(int(max(pl.max(), zf['player'].max())) + 1, -1); pf[zf['player']] = zf['fold']; fold = pf[pl[te]]; y = lab[te]; p_ = pl[te]; hc = np.c_[hd[te], col[te].astype(np.float32)]
prm = dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=.9, bagging_fraction=.5, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=4, seed=1); base = np.bincount(y, minlength=10) / len(y); res = {}
def run(name, X, prm=prm):
    X = np.c_[X, hc].astype(np.float32); P = np.zeros((len(y), 10)); r = np.random.default_rng(0)
    for fd in range(5):
        tr = fold != fd; inner = np.isin(p_, r.choice(np.unique(p_[tr]), int(.1 * len(np.unique(p_[tr]))), replace=False)); a, b = tr & ~inner, tr & inner
        bst = lgb.train(prm, lgb.Dataset(X[a], y[a]), 800, valid_sets=[lgb.Dataset(X[b], y[b])], callbacks=[lgb.early_stopping(40, verbose=False)]); P[fold == fd] = bst.predict(X[fold == fd])
    ll = -np.log(P[np.arange(len(y)), y] + 1e-9).mean(); res[name] = P; print(f'   {name:46s} {X.shape[1]:3d} features: accuracy {np.mean(P.argmax(1) == y):.4f} within one {np.mean(np.abs(P.argmax(1) - y) <= 1):.4f} log-loss {ll:.4f} gain {-np.log(base[y]).mean() - ll:+.4f}  ({time.time() - t0:.0f}s)', flush=True)
run('T=1.0 (v1 summary)', F['T1.0']); run('T=1.25', F['T1.25']); run('T=0.7', F['T0.7']); run('T=2.0', F['T2.0']); run('T=1.0 + T=2.0', np.c_[F['T1.0'], F['T2.0']]); run('T=0.7 + T=1.25 + T=2.0', np.c_[F['T0.7'], F['T1.25'], F['T2.0']])
run('top-3 players (labels, posteriors, games, margin)', F['top']); run('T=1.0 + top-3', np.c_[F['T1.0'], F['top']]); run('T=0.7 + T=1.25 + T=2.0 + top-3', np.c_[F['T0.7'], F['T1.25'], F['T2.0'], F['top']])
run('T=1.0 + top-3, larger trees', np.c_[F['T1.0'], F['top']], {**prm, 'num_leaves': 127, 'min_data_in_leaf': 100})
