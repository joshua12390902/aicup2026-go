"""Per-game MLP on the features, games and player folds of an existing LightGBM stacker (src/stack_cv.py), out-of-fold over players, and
the mixed first level (mean of both per-game probabilities) as a stacker directory of its own for the question models.
  python src/stack_nn.py runs/cv_ABC3d0_v5 [--out runs/cv_ABC3n0_v5] [--mix runs/cv_ABC3m0_v5] [--seeds 3] [--seed-start k]
<out>: nn_f{f}_s{s}.pt (state dicts), nn_qt_f{f}.npy (quantiles), oof.npz, meta.json (kind 'nn').
<mix>: oof.npz (mean of stacker and MLP), meta.json (kind 'mix', parts) - src/fit_agg_gbm.py, src/fit_qset.py and src/predict_stack.py take it
like any stacker directory. Per-game on C3: accuracy 0.394 -> 0.401, log-loss 1.500 -> 1.482 (same margin on the fixed-symmetry table)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch, torch.nn as nn
from stack import load_table
from nnstack import qt_fit, qt_apply, Net, net_predict


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cv'); ap.add_argument('--out', default=''); ap.add_argument('--mix', default=''); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--seed-start', type=int, default=0)
    ap.add_argument('--d', type=int, default=512); ap.add_argument('--layers', type=int, default=3); ap.add_argument('--drop', type=float, default=.3); ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=.05); ap.add_argument('--bs', type=int, default=1024); ap.add_argument('--inner-frac', type=float, default=.12); ap.add_argument('--mix-weight', type=float, default=.5, help='weight of the MLP in <mix>')
    a = ap.parse_args(); dev = 'cuda' if torch.cuda.is_available() else 'cpu'; torch.set_num_threads(4); t0 = time.time(); cv = a.cv.rstrip('/')
    M = json.load(open(os.path.join(cv, 'meta.json'))); z = np.load(os.path.join(cv, 'oof.npz')); key = z['key']; y = z['label'].astype(int); player = z['player']; fold = z['fold'].astype(int); pg = z['probs']; nf = int(fold.max()) + 1
    df = load_table(M.get('cnn', []), M['table']).drop_duplicates('key').set_index('key').loc[key].reset_index(); X = df[M['features']].values.astype(np.float32); del df
    out = a.out or cv + '_nn'; os.makedirs(out, exist_ok=True); print(f'{cv}: {X.shape[0]} games, {X.shape[1]} features, {nf} folds -> {out}', flush=True)
    ll = lambda p, yy: float(-np.log(p[np.arange(len(yy)), yy] + 1e-9).mean()); pn = np.zeros_like(pg); priors = {}; ep_best = []
    for f in range(nf):
        tr = fold != f; te = fold == f; Q = qt_fit(X[tr]); np.save(os.path.join(out, f'nn_qt_f{f}.npy'), Q); Zt = torch.tensor(qt_apply(X, Q), device=dev); yt = torch.tensor(y, device=dev)
        priors[f] = (np.bincount(y[tr], minlength=10) / tr.sum()).tolist()
        for s in range(a.seeds):
            sd = 1000 * a.seed_start + 100 * f + s + 1; r = np.random.default_rng(sd); pls = np.unique(player[tr]); inner = r.choice(pls, int(a.inner_frac * len(pls)), replace=False); isin = np.isin(player, inner)
            A = np.flatnonzero(tr & ~isin); B = np.flatnonzero(tr & isin); torch.manual_seed(sd); m = Net(X.shape[1], a.d, a.layers, a.drop).to(dev); opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=a.wd)
            nb = len(A) // a.bs; sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * nb, pct_start=.1); best = (9., None, 0); At = torch.tensor(A, device=dev)
            for ep in range(a.epochs):
                m.train(); perm = At[torch.randperm(len(At), device=dev)]
                for i in range(nb):
                    b = perm[i * a.bs:(i + 1) * a.bs]; loss = nn.functional.cross_entropy(m(Zt[b]), yt[b]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                v = ll(net_predict(m, Zt[B]), y[B])
                if v < best[0]: best = (v, {k_: v_.detach().clone() for k_, v_ in m.state_dict().items()}, ep + 1)
                if ep + 1 - best[2] >= 8: break   # the inner log-loss turns after 6-15 epochs
            m.load_state_dict(best[1]); torch.save({k_: v_.cpu() for k_, v_ in best[1].items()}, os.path.join(out, f'nn_f{f}_s{s}.pt')); pn[te] += net_predict(m, Zt[te]) / a.seeds; ep_best.append(best[2])
        print(f'fold {f}: stacker acc {(pg[te].argmax(1) == y[te]).mean():.4f} logloss {ll(pg[te], y[te]):.4f} | MLP {(pn[te].argmax(1) == y[te]).mean():.4f} {ll(pn[te], y[te]):.4f}  ({time.time() - t0:.0f}s)', flush=True)
    w = a.mix_weight; mix = (1 - w) * pg + w * pn
    print(f'OOF single: stacker acc {(pg.argmax(1) == y).mean():.4f} logloss {ll(pg, y):.4f} | MLP {(pn.argmax(1) == y).mean():.4f} {ll(pn, y):.4f} | mix (MLP x {w}) {(mix.argmax(1) == y).mean():.4f} {ll(mix, y):.4f} | best epochs {min(ep_best)}-{max(ep_best)}', flush=True)
    keep = {k: M[k] for k in ('features', 'cnn', 'table', 'prior_natural_players') if k in M}
    np.savez(os.path.join(out, 'oof.npz'), key=key, probs=pn, label=z['label'], player=player, fold=z['fold'])
    json.dump({**keep, 'kind': 'nn', 'source': cv, 'folds': nf, 'seeds': a.seeds, 'fold_priors': {str(f): priors[f] for f in range(nf)}, 'params': {k: getattr(a, k) for k in ('d', 'layers', 'drop', 'epochs', 'lr', 'wd', 'bs', 'inner_frac', 'seed_start')}}, open(os.path.join(out, 'meta.json'), 'w'), indent=1)
    if a.mix:
        os.makedirs(a.mix, exist_ok=True); np.savez(os.path.join(a.mix, 'oof.npz'), key=key, probs=mix, label=z['label'], player=player, fold=z['fold'])
        fp = {str(f): ((1 - w) * np.asarray(M['fold_priors'][str(f)]) + w * np.asarray(priors[f])).tolist() for f in range(nf)}
        json.dump({**keep, 'kind': 'mix', 'parts': [cv, out], 'weights': [1 - w, w], 'folds': nf, 'fold_priors': fp}, open(os.path.join(a.mix, 'meta.json'), 'w'), indent=1); print('wrote', out, a.mix, flush=True)


if __name__ == '__main__': main()
