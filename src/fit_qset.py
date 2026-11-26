"""Question-level set models of one pipeline (src/qset.py), for src/predict_stack.py --agg qset.
  python src/fit_qset.py runs/cv_ABC3d0_v5 --table <the stacker's tables> --chan runs/cv_ABC3o0 [--seeds 5] [--nset 5,10,15,20] [--out-prefix qset]
Training questions are drawn on the fly from the stacker's out-of-fold per-game outputs (a player, a size, games without replacement; players
uniformly, so the natural players-per-class prior, as the question GBM). Each seed holds out another 15% of the players for early stopping.
Defaults = the configuration of the "tl" / "noise" variants of experiments/qset.py (lr 1e-3, 2000 steps, check every 100, dropout 0.2).
With --crossval the models are instead fold-crossed over the stacker's player folds and the out-of-fold score on simulated questions is printed.
--mt trains the multi-task set model of src/qset_mt.py instead (softmax + SupCon over players with two disjoint views per step + Gaussian
rank head; no small-loss filter), the third set family (out-prefix qsetM / qsetMN; PLAN 2026-11-07 16:10)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn as nn
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays
from qfeat import arrays
from qset import QSet, tokens, normalise, pad, predict
from qset_mt import MTSet, MTLoss, predict_mt
from agg_compare import scores


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cv'); ap.add_argument('--table', nargs='+', required=True); ap.add_argument('--chan', required=True); ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--nset', default=''); ap.add_argument('--info', action='store_true', help='two more token scalars, PW and HS1 of src/qfeat.py (2026-11-11, E24 / E25)'); ap.add_argument('--xch', nargs='*', default=[], help='extra first-level evidence channels (2026-11-15, E29; pseudo-run dirs with oof.npz on the same rows and folds + meta.json): appended to the tokens'); ap.add_argument('--sd', type=float, default=0., help='self-distillation (E16; harness QLOSS=sd): soft targets (1 - SD) one-hot + SD x posterior of cross-fitted teachers (per stacker fold g: --sd-teachers set models trained on the players outside g, applied to at most 20 games of every player of g); 0 = off'); ap.add_argument('--sd-teachers', type=int, default=2); ap.add_argument('--out-prefix', default='qset'); ap.add_argument('--d', type=int, default=96); ap.add_argument('--layers', type=int, default=2); ap.add_argument('--drop', type=float, default=.2)
    ap.add_argument('--steps', type=int, default=2000); ap.add_argument('--every', type=int, default=100); ap.add_argument('--bs', type=int, default=512); ap.add_argument('--lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=.05)
    ap.add_argument('--noise', type=float, default=0.); ap.add_argument('--mt', action='store_true', help='multi-task set model (src/qset_mt.py)'); ap.add_argument('--no-replace', action='store_true', help='draw the players of a batch without replacement (review 2026-11-08; the default, with replacement, reproduces the saved models)'); ap.add_argument('--mt-lam-a', type=float, default=.3); ap.add_argument('--mt-lam-b', type=float, default=.5); ap.add_argument('--mt-wg', type=float, default=.3, help='weight of the Gaussian head in the predicted probabilities'); ap.add_argument('--same-colour', action='store_true', help='every training question from games of ONE colour (random colour per question), as the test questions; combine with --max-hd 1'); ap.add_argument('--max-hd', type=int, default=-1, help='questions only from games with handicap <= this (1: as the test set); default all games'); ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu'); ap.add_argument('--crossval', action='store_true'); a = ap.parse_args(); torch.set_num_threads(4); dev = a.device; t0 = time.time()
    def ev_of(c):
        z = np.load(os.path.join(c, 'oof.npz')); M = json.load(open(os.path.join(c, 'meta.json'))); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); return z, np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']])
    z, ev = ev_of(a.cv); zc, evo = ev_of(a.chan); key = z['key'].astype(int); assert (zc['key'] == z['key']).all(), 'the opponent stacker must come from the same tables and folds'; y, player, fold = z['label'].astype(int), z['player'], z['fold']
    T = pd.concat([pd.read_pickle(t) for t in a.table]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T); A = arrays(T, z['probs']); X = tokens(ev, evo, G, A, a.info)
    for d_ in a.xch:
        zx = np.load(os.path.join(d_, 'oof.npz')); mx = json.load(open(os.path.join(d_, 'meta.json'))); assert (zx['key'] == z['key']).all() and (zx['fold'] == fold).all(), f'{d_}: other rows or folds than {a.cv}'
        X = np.concatenate([X, (np.log(zx['probs'] + 1e-9) - np.log(np.array([mx['fold_priors'][str(k)] for k in range(5)])[fold])).astype(X.dtype)], 1)
    mu, sd = X.mean(0), X.std(0); Xt = torch.tensor(normalise(X, mu, sd), device=dev)
    by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; pls = np.array(sorted(by)); py = {p: int(y[by[p][0]]) for p in pls}; pf = {p: int(fold[by[p][0]]) for p in pls}
    if a.max_hd >= 0: by = {p: (ii[A['HD'][ii] <= a.max_hd] if (A['HD'][ii] <= a.max_hd).any() else ii) for p, ii in by.items()}  # a player without such a game keeps all games (rare)
    sizes = [int(v) for v in a.nset.split(',')] if a.nset else None
    col = T['color'].values.astype(int)
    def pool(r, p):
        ii = by[p]
        if a.same_colour: c = int(r.integers(0, 2)); jj = ii[col[ii] == c]; jj = jj if len(jj) else ii[col[ii] == 1 - c]; ii = jj if len(jj) else ii
        return ii
    def size(r): return int(r.choice(sizes)) if sizes else int(r.integers(1, 21))
    def draw(r, p): ii = pool(r, p); return r.choice(ii, min(size(r), len(ii)), replace=False)
    def two_views(r, p):   # two disjoint game subsets of one player (the positive pair of the contrastive head); a player with < 3 games left: an independent draw
        ii = pool(r, p); v1 = r.choice(ii, min(size(r), len(ii)), replace=False); rest = np.setdiff1d(ii, v1)
        return v1, (r.choice(rest, min(size(r), len(rest)), replace=False) if len(rest) >= 3 else r.choice(ii, min(size(r), len(ii)), replace=False))
    pred = (lambda ms, X_, qs: predict_mt(ms, X_, qs, a.mt_wg)) if a.mt else predict
    def fit(cand, sd_, soft=None):
        r = np.random.default_rng(sd_); inner = set(r.choice(cand, int(.15 * len(cand)), replace=False).tolist()); trp = np.array([p for p in cand if p not in inner]); inn = sorted(inner)
        rv = np.random.default_rng(7); VQ = [draw(rv, p) for p in inn for _ in range(6)]; Vy = np.array([py[p] for p in inn for _ in range(6)])
        torch.manual_seed(sd_); model = (MTSet(X.shape[1], a.d, a.layers, a.drop) if a.mt else QSet(X.shape[1], a.d, a.layers, a.drop)).to(dev); crit = MTLoss(a.mt_lam_a, a.mt_lam_b, drop_frac=0.).to(dev) if a.mt else None
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd); sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.05); best = (9., None, 0)
        for step in range(1, a.steps + 1):
            model.train()
            if a.mt:   # bs // 2 players x two views; the same player id marks the positive pair
                pp = r.choice(trp, a.bs // 2, replace=not a.no_replace); vs = [two_views(r, p) for p in pp]; x, mk = pad(Xt, [v[0] for v in vs] + [v[1] for v in vs]); x = x + a.noise * torch.randn_like(x) if a.noise else x
                loss, _ = crit(model(x, mk), torch.tensor([py[p] for p in pp] * 2, device=dev), torch.arange(len(pp), device=dev).repeat(2), step)
            else:
                pp = r.choice(trp, a.bs, replace=not a.no_replace); x, mk = pad(Xt, [draw(r, p) for p in pp]); x = x + a.noise * torch.randn_like(x) if a.noise else x
                loss = nn.functional.cross_entropy(model(x, mk), torch.tensor([py[p] for p in pp], device=dev)) if soft is None else -(torch.tensor(np.stack([soft[p] for p in pp]), dtype=torch.float32, device=dev) * torch.log_softmax(model(x, mk), 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step()
            if step % a.every == 0:
                pv = pred([model], Xt, VQ); ll = -np.log(pv[np.arange(len(Vy)), Vy] + 1e-9).mean()
                if ll < best[0]: best = (ll, {k: v.detach().clone() for k, v in model.state_dict().items()}, step)
        model.load_state_dict(best[1]); return model, best[0], best[2]
    if a.crossval:
        rq = np.random.default_rng(a.seed); Q = [(p, draw(rq, p)) for p in pls for _ in range(3)]; qy = np.array([py[p] for p, _ in Q]); qf = np.array([pf[p] for p, _ in Q]); P = np.zeros((len(Q), NUM_CLASSES))
        for fd in range(5):
            m = np.flatnonzero(qf == fd); ms = [fit(np.array([p for p in pls if pf[p] != fd]), 1000 * a.seed + 100 * fd + s + 1)[0] for s in range(a.seeds)]; P[m] = pred(ms, Xt, [Q[j][1] for j in m])
        print(f'{a.cv}: fold-crossed set model on {len(Q)} simulated questions: score {scores(decide(P), qy).mean():.4f} logloss {-np.log(P[np.arange(len(qy)), qy] + 1e-9).mean():.4f}  ({time.time() - t0:.0f}s)'); return
    soft = None
    if a.sd > 0:   # cross-fitted teachers -> one posterior per player -> soft targets of the students (as experiments/qset_big.py QLOSS=sd, without an evaluation fold)
        assert not a.mt and not a.crossval; soft = {}
        for g in range(5):
            tm = [fit(np.array([p for p in pls if pf[p] != g]), 1000 * a.seed + 60 + 4 * g + s + (20 if sizes else 0))[0] for s in range(a.sd_teachers)]; tgt = [p for p in pls if pf[p] == g]
            P = pred(tm, Xt, [by[p] if len(by[p]) <= 20 else np.random.default_rng(int(p)).choice(by[p], 20, replace=False) for p in tgt])
            for p, pr in zip(tgt, P): soft[p] = (1 - a.sd) * np.eye(NUM_CLASSES)[py[p]] + a.sd * pr
        tl = np.array([py[p] for p in pls]); tp_ = np.stack([soft[p] for p in pls]); print(f'  teachers: soft-target argmax = label {(tp_.argmax(1) == tl).mean():.3f}  ({time.time() - t0:.0f}s)', flush=True)
    for s in range(a.seeds):
        model, ll, st = fit(pls, 1000 * a.seed + s + 1, soft); torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(a.cv, f'{a.out_prefix}_s{s}.pt')); print(f'  seed {s}: inner logloss {ll:.4f} at step {st}  ({time.time() - t0:.0f}s)', flush=True)
    json.dump({'version': 1, 'chan': a.chan, 'd': a.d, 'layers': a.layers, 'drop': a.drop, 'nfeat': int(X.shape[1]), 'mu': mu.tolist(), 'sd': sd.tolist(), 'nset': a.nset, 'max_hd': a.max_hd, 'same_colour': a.same_colour, 'seeds': a.seeds, 'profiles': list(G['prof']), 'mt': bool(a.mt), 'info': bool(a.info), 'xch': list(a.xch), 'sd_alpha': a.sd, 'sd_teachers': a.sd_teachers if a.sd > 0 else None, 'w_gauss': a.mt_wg if a.mt else None, 'mt_lam': [a.mt_lam_a, a.mt_lam_b] if a.mt else None}, open(os.path.join(a.cv, f'{a.out_prefix}_meta.json'), 'w'))
    _m = json.load(open(os.path.join(a.cv, f'{a.out_prefix}_meta.json'))); assert isinstance(_m['sd'], list) and len(_m['sd']) == X.shape[1] == len(_m['mu']), 'meta: mu / sd must be the per-feature normalisation arrays'
    print(f'{a.cv}: {a.seeds} {"multi-task " if a.mt else ""}set models ({X.shape[1]} token features, {len(key)} games, {len(pls)} players) -> {a.out_prefix}_s*.pt')


if __name__ == '__main__':
    main()
