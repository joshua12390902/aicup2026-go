"""Variance components of the per-game evidence of the production stackers, in class units.
Scalar evidence: cross-fitted ridge of the class index on the per-game evidence vector, rescaled so that the player mean has slope 1 on the label (unshrunk).
Components: player-level persistent offset u, game-level a, move-level b/m (m = target moves)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_q as H
D = H.load('C3'); T = D['T']; z = D['z']; zc = D['zc']; y = z['label'].astype(int); pl = z['player']; fold = z['fold']
hd = np.nan_to_num(T['hd'].values.astype(float)); ok = hd < 2; m = (T['n_moves'].values // 2).astype(float)
def ev(zz):
    P = zz['probs']; pr = np.stack([np.bincount(y[fold != f], minlength=10) / (fold != f).sum() for f in range(5)])
    return np.log(P + 1e-9) - np.log(pr[fold])
Et, Eo = ev(z), ev(zc)
def scalar(E):
    x = np.zeros(len(y))
    for f in range(5):
        tr = (fold != f) & ok; A = np.c_[E[tr], np.ones(tr.sum())]; w = np.linalg.solve(A.T @ A + 1e-3 * np.eye(A.shape[1]), A.T @ y[tr]); x[fold == f] = np.c_[E[fold == f], np.ones((fold == f).sum())] @ w
    return x
bins = [50, 70, 90, 110, 130, 150, 400]
for name, E in (('target side', Et), ('opponent side', Eo), ('both sides', np.c_[Et, Eo])):
    x = scalar(E); df = pd.DataFrame(dict(p=pl[ok], y=y[ok], x=x[ok], m=m[ok]))
    g = df.groupby('p').agg(x=('x', 'mean'), y=('y', 'first'), n=('x', 'size')); g = g[g.n >= 8]
    beta, c0 = np.polyfit(g.y, g.x, 1); df = df[df.p.isin(g.index)].copy(); df['x'] = (df.x - c0) / beta; g['x'] = (g.x - c0) / beta
    df['r'] = df.x - df.p.map(g.x); df['w'] = df.p.map(g.n / (g.n - 1)); wv = (df.r ** 2 * df.w).mean()
    # player-level offset variance = var(player mean - label) - within/n
    off = g.x - g.y; pv = off.var() - (wv / g.n).mean()
    V = []; M = []
    for a, b in zip(bins[:-1], bins[1:]):
        t = df[(df.m >= a) & (df.m < b)]; V.append((t.r ** 2 * t.w).mean()); M.append((1 / t.m).mean())
    b_, a_ = np.polyfit(M, V, 1)
    print(f'{name}: shrink slope {beta:.3f}; within-player game var {wv:.3f} (sd {np.sqrt(wv):.3f}); persistent player offset var {pv:.3f} (sd {np.sqrt(max(pv, 0)):.3f})')
    print('   var by m bins:', ' '.join(f'{v:.2f}' for v in V), f'| fit a {a_:.3f} (game-level sd {np.sqrt(max(a_, 0)):.2f}) b {b_:.0f} -> at m=110 move-level {b_ / 110:.3f}, move share {b_ / 110 / (a_ + b_ / 110):.2f}')
    for n in (5, 10, 15, 20, 40):
        print(f'   n={n:2d}: noise var {wv / n:.3f} + offset var {pv:.3f} -> total sd {np.sqrt(wv / n + pv):.3f} classes; if move-level noise halved: {np.sqrt((a_ + b_ / 220) / n + pv):.3f}; if game-level removed: {np.sqrt((b_ / 110) / n + pv):.3f}')
