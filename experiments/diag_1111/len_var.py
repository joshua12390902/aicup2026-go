"""Within-player variance of unshrunk per-game strength statistics versus game length (target moves m): Var = a + b/m ?
a = game-level variance (does not shrink with more moves), b/m = move-sampling variance."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_q as H
D = H.load('C3'); T = D['T']; z = D['z']; y = z['label'].astype(int); pl = z['player']; P = z['probs']
hd = np.nan_to_num(T['hd'].values.astype(float)); ok = hd < 2
m = (T['n_moves'].values // 2).astype(float)
print('games', len(T), 'HD<=1', ok.sum(), 'players', len(set(pl)), 'target moves quantiles', np.quantile(m[ok], [.05, .25, .5, .75, .95]))
acc = (P.argmax(1) == y)
bins = [50, 70, 90, 110, 130, 150, 400]
print('\nsingle-game accuracy / logloss of the full per-game model by number of target moves')
for a, b in zip(bins[:-1], bins[1:]):
    s = ok & (m >= a) & (m < b)
    print(f'm {a:3d}-{b:3d}  n {s.sum():6d}  acc {acc[s].mean():.4f}  logloss {-np.log(P[s, y[s]] + 1e-9).mean():.4f}  label mean {y[s].mean():.2f}')
for col in ['x_mle', 't_postmean_exp_rank', 't_lhd_last_first', 't_ll_mean', 't_lp_mean', 'y_mle' if 'y_mle' in T else 'o_postmean_exp_rank']:
    if col not in T: print('missing', col); continue
    x = T[col].values.astype(float); s = ok & np.isfinite(x)
    df = pd.DataFrame(dict(p=pl[s], y=y[s], x=x[s], m=m[s]))
    # units: slope of class index on the player mean (players with >= 8 games)
    g = df.groupby('p').agg(x=('x', 'mean'), y=('y', 'first'), n=('x', 'size')); g = g[g.n >= 8]
    beta = np.polyfit(g.y, g.x, 1)[0]  # x units per class
    df = df[df.p.isin(g.index)]; df['r'] = (df.x - df.p.map(g.x)) / beta
    # correct the within-player deviation variance for the estimated mean: factor n/(n-1)
    df['w'] = df.p.map(g.n / (g.n - 1))
    print(f'\n{col}: slope {beta:.3f} per class; player-mean residual sd (classes) {np.std(g.x / beta - np.polyval(np.polyfit(g.y, g.x / beta, 1), g.y)):.3f}; within-player game sd (classes) {np.sqrt((df.r ** 2 * df.w).mean()):.3f}')
    V = []; M = []
    for a, b in zip(bins[:-1], bins[1:]):
        t = df[(df.m >= a) & (df.m < b)]; v = (t.r ** 2 * t.w).mean(); V.append(v); M.append((1 / t.m).mean())
        print(f'  m {a:3d}-{b:3d}  n {len(t):6d}  within-player var {v:.3f} (sd {np.sqrt(v):.3f})')
    b_, a_ = np.polyfit(M, V, 1)
    print(f'  fit var = a + b/m: a {a_:.3f}  b {b_:.1f}  -> at m=110: game-level {a_:.3f} vs move-level {b_ / 110:.3f}  (move share {b_ / 110 / (a_ + b_ / 110):.2f})')
