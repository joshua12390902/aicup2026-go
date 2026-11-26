"""A second model family for the first level: a per-game MLP on the same features, the same games and the same player folds as the
LightGBM stacker runs/cv_AB<TAG>d{k}_v5 (out-of-fold over players). Question: does the mean of both per-game probabilities beat the
stacker alone, per game and then at the question level (experiments/qset_big.py on the pseudo-pipeline written here)?
  python experiments/nn_stack.py [k=0] [TAG=C3] [--seeds 3] [--d 512] [--layers 3] [--drop 0.3] [--epochs 40]
Writes runs/cv_ABM<TAG>d{k}_v5/{oof.npz, meta.json} (probs = mean of stacker and MLP), runs/cv_ABN<TAG>d{k}_v5 (MLP alone) and links the
opponent stacker, so that  python experiments/qset_big.py 0 k e M<TAG>  evaluates the question models on the mixed evidence."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.preprocessing import QuantileTransformer
from stack import load_table
ap = argparse.ArgumentParser(); ap.add_argument('k', nargs='?', type=int, default=0); ap.add_argument('tag', nargs='?', default='C3'); ap.add_argument('--seeds', type=int, default=3)
ap.add_argument('--d', type=int, default=512); ap.add_argument('--layers', type=int, default=3); ap.add_argument('--drop', type=float, default=.3); ap.add_argument('--epochs', type=int, default=40)
ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=.05); ap.add_argument('--bs', type=int, default=1024); ap.add_argument('--smooth', type=float, default=0.); ap.add_argument('--name', default=''); ap.add_argument('--cv', default='', help='stacker directory if not runs/cv_AB<TAG>d{k}_v5 (e.g. runs/cv_ABf_v5 with TAG F: fixed symmetry, the leak check)')
a = ap.parse_args(); dev = 'cuda'; torch.set_num_threads(4); t0 = time.time(); K, TAG = a.k, a.tag
cv = a.cv or f'runs/cv_AB{TAG}d{K}_v5'; M = json.load(open(cv + '/meta.json')); z = np.load(cv + '/oof.npz'); key = z['key'].astype(int); y = z['label'].astype(int); player = z['player']; fold = z['fold']; pg = z['probs']
df = load_table(M['cnn'], M['table']).drop_duplicates('key').set_index('key').loc[key].reset_index()
X = df[M['features']].values.astype(np.float32); X[~np.isfinite(X)] = np.nan; print(f'{cv}: {X.shape[0]} games, {X.shape[1]} features, {np.isnan(X).mean() * 100:.2f}% missing  ({time.time() - t0:.0f}s)', flush=True)


class Net(nn.Module):
    def __init__(s, d_in, d, layers, drop):
        super().__init__(); L = [nn.Linear(d_in, d)]
        for _ in range(layers): L += [nn.BatchNorm1d(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d)]
        s.body = nn.Sequential(*L[:-1]); s.head = nn.Linear(d, 10)
    def forward(s, x): return s.head(s.body(x))


def predict(m, x):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(x), 8192): out.append(torch.softmax(m(x[i:i + 8192]), 1))
    return torch.cat(out).cpu().numpy()


ll = lambda p, yy: float(-np.log(p[np.arange(len(yy)), yy] + 1e-9).mean()); pn = np.zeros_like(pg)
for f in range(5):
    tr = fold != f; te = fold == f
    qt = QuantileTransformer(n_quantiles=1000, output_distribution='normal', subsample=200000, random_state=0).fit(X[tr]); Z = np.nan_to_num(np.clip(qt.transform(X), -5, 5)).astype(np.float32)
    Zt = torch.tensor(Z, device=dev); yt = torch.tensor(y, device=dev)
    for s in range(a.seeds):
        r = np.random.default_rng(100 * f + s + 1 + 1000 * K); pls = np.unique(player[tr]); inner = r.choice(pls, int(.12 * len(pls)), replace=False); isin = np.isin(player, inner); A = np.flatnonzero(tr & ~isin); B = np.flatnonzero(tr & isin)
        torch.manual_seed(100 * f + s + 1); m = Net(X.shape[1], a.d, a.layers, a.drop).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd); steps = a.epochs * (len(A) // a.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=.1); best = (9., None, 0); At = torch.tensor(A, device=dev)
        for ep in range(a.epochs):
            m.train(); perm = At[torch.randperm(len(At), device=dev)]
            for i in range(len(A) // a.bs):
                b = perm[i * a.bs:(i + 1) * a.bs]; loss = nn.functional.cross_entropy(m(Zt[b]), yt[b], label_smoothing=a.smooth); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            v = ll(predict(m, Zt[B]), y[B])
            if v < best[0]: best = (v, {k_: v_.detach().clone() for k_, v_ in m.state_dict().items()}, ep + 1)
        m.load_state_dict(best[1]); pn[te] += predict(m, Zt[te]) / a.seeds
        print(f'  fold {f} seed {s}: inner logloss {best[0]:.4f} at epoch {best[2]}/{a.epochs}  ({time.time() - t0:.0f}s)', flush=True)
    mix = (pg[te] + pn[te]) / 2
    print(f'fold {f}: stacker acc {(pg[te].argmax(1) == y[te]).mean():.4f} logloss {ll(pg[te], y[te]):.4f} | MLP {(pn[te].argmax(1) == y[te]).mean():.4f} {ll(pn[te], y[te]):.4f} | mean {(mix.argmax(1) == y[te]).mean():.4f} {ll(mix, y[te]):.4f}', flush=True)
print(f'ALL: stacker acc {(pg.argmax(1) == y).mean():.4f} logloss {ll(pg, y):.4f} | MLP {(pn.argmax(1) == y).mean():.4f} {ll(pn, y):.4f}', end='')
for w in (.25, .5, .75): mix = (1 - w) * pg + w * pn; print(f' | MLP x {w}: {(mix.argmax(1) == y).mean():.4f} {ll(mix, y):.4f}', end='')
print(flush=True)
for nm, pr in (('M', (pg + pn) / 2), ('N', pn)):
    out = f'runs/cv_AB{nm}{TAG}{a.name}d{K}_v5'; os.makedirs(out, exist_ok=True); np.savez(out + '/oof.npz', key=z['key'], probs=pr, label=z['label'], player=z['player'], fold=z['fold'])
    json.dump({'fold_priors': M['fold_priors'], 'source': cv, 'args': vars(a)}, open(out + '/meta.json', 'w')); lk = f'runs/cv_AB{nm}{TAG}{a.name}o{K}'
    if not os.path.exists(lk) and os.path.exists(f'runs/cv_AB{TAG}o{K}'): os.symlink(os.path.abspath(f'runs/cv_AB{TAG}o{K}'), lk)
    print('wrote', out)
