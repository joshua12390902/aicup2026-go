"""Do features from a real KataGo search (32 visits per position) carry information beyond the raw-NN stacker? Validation-player games only.
Residual test: LightGBM boosted on top of the stacker's out-of-fold log-probabilities (init_score), folds over players; a feature set without new information stops after a few useless trees.
Retrain test: per-game LightGBM from scratch on table+CNN with and without the search features, same folds."""
import sys, os, json, glob, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from stack import add_cnn
from common import decide, NUM_CLASSES
from agg_compare import scores
cv = 'runs/cv_AB_v5'; D = sys.argv[1] if len(sys.argv) > 1 else 'data_proc/exp/search32'
rows = []
for fp in sorted(glob.glob(f'{D}/search_*.pkl')):
    for g in pickle.load(open(fp, 'rb')):
        T = g['n_moves']; first = 1 if g['hd'] >= 2 else 0; col = g['color']; sl, sw = g['slead'], g['swr']; ll = np.full(T, np.nan); wl = np.full(T, np.nan); ll[:-1] = sl[:-1] + sl[1:]; wl[:-1] = sw[:-1] - (1 - sw[1:]); f = {'key': g['key']}
        for pre, idx in (('s_t_', np.arange((col + first) & 1, T, 2)), ('s_o_', np.arange(1 - ((col + first) & 1), T, 2))):
            if len(idx) < 3: continue
            v = idx[idx < T - 1]; a = ll[v]; a = a[np.isfinite(a)]; w = wl[v]; w = w[np.isfinite(w)]; od = g['order'][idx].astype(float); vs = g['vshare'][idx]; before = sl[v]
            f[pre + 'll_mean'] = a.mean(); f[pre + 'll_med'] = np.median(a); f[pre + 'll_q90'] = np.quantile(a, .9); f[pre + 'll_std'] = a.std(); f[pre + 'wl_mean'] = w.mean(); f[pre + 'wl_q90'] = np.quantile(w, .9)
            for th in (1, 2, 5, 10, 20): f[pre + f'll_gt{th}'] = (a > th).mean()
            m = v < 100; f[pre + 'll_p100'] = np.nanmean(ll[v[m]]) if m.any() else np.nan; und = np.abs(before) < 20; f[pre + 'll_undec'] = np.nanmean(ll[v[und]]) if und.any() else np.nan; f[pre + 'll_reg'] = np.nanmean(ll[v] / (1 + np.abs(before) / 15))
            f[pre + 'top1'] = (od == 0).mean(); f[pre + 'top3'] = ((od >= 0) & (od < 3)).mean(); f[pre + 'novisit'] = (od < 0).mean(); f[pre + 'vshare'] = vs.mean()
            for name, lo, hi in (('open', 0, 60), ('mid', 60, 160), ('end', 160, 10 ** 9)):
                q = (v >= lo) & (v < hi)
                if q.any(): f[pre + name + '_ll'] = np.nanmean(ll[v[q]]); f[pre + name + '_top1'] = (g['order'][v[q]] == 0).mean()
        rows.append(f)
S = pd.DataFrame(rows).drop_duplicates('key').set_index('key'); cols = list(S.columns); print(len(S), 'games', len(cols), 'search features', flush=True)
M = json.load(open(f'{cv}/meta.json')); z = np.load(f'{cv}/oof.npz'); pos = {int(k): i for i, k in enumerate(z['key'])}; keep = [k for k in S.index if k in pos]; ii = np.array([pos[k] for k in keep]); S = S.loc[keep]
y = z['label'][ii].astype(int); f = z['fold'][ii]; player = z['player'][ii]; pri = np.array([M['fold_priors'][str(k)] for k in range(5)])
tab = pd.concat([pd.read_pickle(t) for t in ('data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl')]).drop_duplicates('key').set_index('key').loc[keep].reset_index(); logits = {}
for p in M['cnn']:
    c = np.load(p); L = c['logits']; logits.update({int(k): L[i] for i, k in enumerate(c['key'])})
add_cnn(tab, np.stack([logits[int(k)] for k in keep]))
print('corr with label, target side:', {c: round(float(np.corrcoef(np.nan_to_num(S[c].values.astype(float)), y)[0, 1]), 3) for c in ('s_t_ll_mean', 's_t_ll_med', 's_t_ll_undec', 's_t_ll_p100', 's_t_top1', 's_t_top3', 's_t_novisit', 's_t_ll_gt5')}, flush=True)
print('same for raw NN:', {c: round(float(np.corrcoef(np.nan_to_num(tab[c].values.astype(float)), y)[0, 1]), 3) for c in ('t_ll_mean', 't_wl_mean', 't_top1', 't_top3', 't_ll_big')}, flush=True)
print(S.groupby(y)[['s_t_ll_mean', 's_t_ll_med', 's_t_top1', 's_t_novisit']].mean().round(3).to_string(), flush=True)
L0 = np.log(z['probs'][ii] + 1e-9); pp = np.unique(player); idx = {p: np.flatnonzero(player == p) for p in pp}; qy = np.array([y[idx[p][0]] for p in pp]); r = np.random.default_rng(0)
def sm(Z): Z = Z - Z.max(1, keepdims=True); P = np.exp(Z); return P / P.sum(1, keepdims=True)
ll_ = lambda P: -np.log(P[np.arange(len(y)), y] + 1e-9)
P0 = sm(L0); print(f'stacker OOF on these games: logloss {ll_(P0).mean():.4f} acc {(P0.argmax(1)==y).mean():.4f}', flush=True)
def residual(X, name):
    P = np.zeros_like(P0); its = []
    for k in range(5):
        tr = f != k; te = f == k; pls = np.unique(player[tr]); Z = np.zeros((te.sum(), NUM_CLASSES))
        for s in range(5):
            inner = np.random.default_rng(1000 * k + s).choice(pls, int(.2 * len(pls)), replace=False); isin = np.isin(player, inner); A = tr & ~isin; B = tr & isin
            da = lgb.Dataset(X[A], y[A], init_score=L0[A].ravel(order='F')); db = lgb.Dataset(X[B], y[B], init_score=L0[B].ravel(order='F'), reference=da)
            b = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.02, num_leaves=7, min_data_in_leaf=50, feature_fraction=.5, bagging_fraction=.8, bagging_freq=1, lambda_l2=10., verbose=-1, num_threads=6, seed=s + 1), da, 1000, valid_sets=[db], callbacks=[lgb.early_stopping(50, verbose=False)]); its.append(b.best_iteration); Z += (L0[te] + b.predict(X[te], raw_score=True, num_iteration=b.best_iteration)) / 5
        P[te] = sm(Z)
    d = np.array([ll_(P)[idx[p]].mean() - ll_(P0)[idx[p]].mean() for p in pp]); bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f'residual {name:18s}: mean trees {np.mean(its):.0f}, logloss {ll_(P).mean():.4f} ({d.mean():+.4f} [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]), acc {(P.argmax(1)==y).mean():.4f}', flush=True); return P
rawc = [c for c in ('t_ll_mean', 't_ll_q90', 't_ll_big', 't_wl_mean', 't_wl_q90', 't_wl_big', 't_wl_huge', 't_top1', 't_top3', 't_top10', 'o_ll_mean', 'o_ll_q90', 'o_ll_big', 'o_wl_mean', 'o_top1', 'o_top3', 'topen_ll_mean', 'tmid_ll_mean', 'tend_ll_mean') if c in tab]
Ps = residual(S[cols].values.astype(np.float32), 'search features'); Pc = residual(tab[rawc].values.astype(np.float32), 'raw-NN control')
pri_ = np.bincount(y, minlength=NUM_CLASSES) / len(y)
def q(P, T=0.5):
    ev = np.log(P + 1e-9) - np.log(pri[f]); Z = np.stack([ev[idx[p]].mean(0) / T + np.log(M['prior_natural_players']) for p in pp]); return sm(Z)
for nm, P in (('search residual', Ps), ('control residual', Pc)):
    d = scores(decide(q(P)), qy) - scores(decide(q(P0)), qy); bs = [d[r.integers(0, len(d), len(d))].mean() for _ in range(2000)]; print(f'n=4 questions {nm}: base {scores(decide(q(P0)), qy).mean():.4f} new {scores(decide(q(P)), qy).mean():.4f} diff {d.mean():+.4f} [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]', flush=True)
