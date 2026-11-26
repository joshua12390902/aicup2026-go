"""Is there rank information in the frozen human-SL trunk beyond our KataGo features? Sample games, per target move: trunk mean-pool (384),
trunk at the played move (384), log p(played | rank unknown), per game the mean (and std of log p). LightGBM, 5-fold by player,
against the same games' KataGo-table features (cv_AB_v5 feature list) and the CNN v5 logits, and the union.
  python experiments/hsl_probe2.py [--per-rank 600] [--cap 40]"""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import numpy as np, pandas as pd, torch, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from hsl import build, meta_row
from hsl_data import build_many, unpack
ap = argparse.ArgumentParser(); ap.add_argument('--per-rank', type=int, default=600); ap.add_argument('--cap', type=int, default=40); ap.add_argument('--out', default='data_proc/exp/hsl_probe2.npz'); a = ap.parse_args()
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); torch.cuda.set_per_process_memory_fraction(0.22)
T = pd.read_pickle('data_proc/kata_gamesA.pkl'); meta = json.load(open('runs/cv_AB_v5/meta.json')); feats = [c for c in meta['features'] if c in T.columns and not c.startswith('cnn_')]
rng = np.random.default_rng(0); pick = pd.concat([g.sample(min(a.per_rank, len(g)), random_state=0) for _, g in T.groupby('label')]).sample(frac=1, random_state=1)
games = pick['key'].astype(int).values; y = pick['label'].astype(int).values; player = pick['player'].values; print(len(games), 'games', np.bincount(y).tolist(), flush=True)
if not os.path.exists(a.out):
    dev = torch.device('cuda'); model, cfg = build(dev); cap = {}; model.blocks[-1].register_forward_hook(lambda m, i, o: cap.__setitem__('t', o))
    M = torch.from_numpy(meta_row(None)).to(dev)
    rows = {}; t0 = time.time(); nb = 0
    def run(B, G, A):
        x = torch.from_numpy(unpack(B)).to(dev); g = torch.from_numpy(G).to(dev); m = M.expand(len(x), -1)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            out = model(x, g, input_meta=m)
        t = cap['t'].float(); pol = out[0][0].float()[:, 0, :]; lp = torch.log_softmax(pol, 1)[torch.arange(len(x)), torch.as_tensor(A, device=dev).long()]
        at = t.flatten(2)[torch.arange(len(x)), :, torch.as_tensor(A, device=dev).long()]
        return t.mean((2, 3)).cpu().numpy(), at.cpu().numpy(), lp.cpu().numpy()
    for g, B, G, A, mover in build_many(games, a.cap, 'target', nproc=12):
        if len(A) == 0: continue
        pm, at, lp = run(B, G, A); rows[g] = np.concatenate([pm.mean(0), at.mean(0), [lp.mean(), lp.std(), len(A)]]); nb += 1
        if nb % 500 == 0: print(f'  {nb} games {time.time() - t0:.0f}s', flush=True)
    keys = np.array(list(rows)); X = np.stack([rows[k] for k in keys]).astype(np.float32); np.savez(a.out, key=keys, X=X); print('features', X.shape, f'{time.time() - t0:.0f}s', flush=True)
z = np.load(a.out); key = z['key']; X = z['X']; ok = np.isin(games, key); pos = {int(k): i for i, k in enumerate(key)}; Xh = np.stack([X[pos[int(g)]] for g in games[ok]]); y = y[ok]; player = player[ok]; games = games[ok]
Tk = T.set_index('key').loc[games]; Xk = Tk[feats].values.astype(np.float32)
C = np.load('data_proc/cnn_logits_v5_A.npz'); ci = {int(k): i for i, k in enumerate(C['key'])}; Xc = np.stack([C['logits'][ci[int(g)]] for g in games]).astype(np.float32)
print('arms: hsl', Xh.shape, 'kata', Xk.shape, 'cnn', Xc.shape, flush=True)
folds = np.zeros(len(y), int)
for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(y)), y, player)): folds[te] = f
def cv(Xa, name):
    oof = np.zeros((len(y), 10))
    for f in range(5):
        tr, te = folds != f, folds == f; ptr = np.unique(player[tr]); inner = np.isin(player, np.random.default_rng(f).choice(ptr, int(.15 * len(ptr)), replace=False))
        b = lgb.train(dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=31, min_data_in_leaf=40, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=1., verbose=-1, num_threads=12, seed=f),
                      lgb.Dataset(Xa[tr & ~inner], y[tr & ~inner]), 3000, valid_sets=[lgb.Dataset(Xa[tr & inner], y[tr & inner])], callbacks=[lgb.early_stopping(100, verbose=False)]); oof[te] = b.predict(Xa[te])
    acc = (oof.argmax(1) == y).mean(); ll = -np.log(oof[np.arange(len(y)), y] + 1e-9).mean(); adj = (np.abs(oof.argmax(1) - y) <= 1).mean()
    print(f'{name:22s} single-game acc {acc:.4f}  within-1 {adj:.4f}  logloss {ll:.4f}', flush=True); return oof
cv(Xh[:, -3:], 'hsl logp only'); cv(Xh, 'hsl trunk (771)'); cv(Xc, 'cnn v5 logits'); cv(Xk, 'kata table'); cv(np.concatenate([Xk, Xc], 1), 'kata + cnn (= stacker)'); cv(np.concatenate([Xk, Xc, Xh], 1), 'kata + cnn + hsl')
