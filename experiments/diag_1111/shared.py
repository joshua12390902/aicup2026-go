"""Within-player, between-game co-variation of the TARGET-ONLY evidence and the OPPONENT-ONLY evidence (two stackers with disjoint inputs).
A shared game-level component = either the rank at game time varies across a player's games (drift), or a shared game context (measurement nuisance)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_q as H
D = H.load('C3'); T = D['T']; z = D['z']; zc = D['zc']; y = z['label'].astype(int); pl = z['player']; fold = z['fold']; key = z['key'].astype(int)
zt = np.load('runs/cv_ABC3tonly0/oof.npz'); assert (zt['key'].astype(int) == key).all()
hd = np.nan_to_num(T['hd'].values.astype(float)); ok = hd < 2
pr = np.stack([np.bincount(y[fold != f], minlength=10) / (fold != f).sum() for f in range(5)])
def scal(zz):
    E = np.log(zz['probs'] + 1e-9) - np.log(pr[fold]); x = np.zeros(len(y))
    for f in range(5):
        tr = (fold != f) & ok; A_ = np.c_[E[tr], np.ones(tr.sum())]; w = np.linalg.solve(A_.T @ A_ + 1e-3 * np.eye(11), A_.T @ y[tr]); x[fold == f] = np.c_[E[fold == f], np.ones((fold == f).sum())] @ w
    return x
xt, xo, xf = scal(zt), scal(zc), scal(z)
gz = np.load('data_proc/v11/games.npz'); allp = gz['player'] if 'player' in gz else None
df = pd.DataFrame(dict(p=pl, y=y, xt=xt, xo=xo, xf=xf, hd=hd, nm=T['n_moves'].values, wr=np.nan_to_num(T['g_final_wr_target'].values.astype(float)), al=np.nan_to_num(T['g_abs_lead_mean'].values.astype(float))))[ok]
df['n'] = df.groupby('p').xt.transform('size'); df = df[df.n >= 8].copy()
gm = df.groupby('p').agg(xt=('xt', 'mean'), xo=('xo', 'mean'), xf=('xf', 'mean'), y=('y', 'first'))
for c in ('xt', 'xo', 'xf'):
    b = np.polyfit(gm.y, gm[c], 1)[0]; df[c[1]] = df[c] / b; df['r' + c[1]] = df[c[1]] - df.groupby('p')[c[1]].transform('mean'); df['r' + c[1]] *= np.sqrt(df.n / (df.n - 1))
print('players', df.p.nunique(), 'games', len(df))
def rep(t, name):
    c = np.cov(t.rt, t.ro); print(f'{name:34s} n {len(t):6d}  var target-only {c[0, 0]:.3f}  var opp-only {c[1, 1]:.3f}  cov {c[0, 1]:+.3f}  corr {c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]):+.3f}')
rep(df, 'all HD<=1'); rep(df[df.hd == 0], 'HD0'); rep(df[df.hd == 1], 'HD1')
rep(df[(df.hd == 0) & (df.y <= 3)], 'HD0 kyu classes'); rep(df[(df.hd == 0) & (df.y >= 4)], 'HD0 dan classes')
if allp is not None:
    cnt = pd.Series(allp).value_counts(); df['act'] = df.p.map(cnt)
    for a, b in ((0, 30), (30, 60), (60, 120), (120, 250), (250, 10 ** 6)): rep(df[(df.hd == 0) & (df.act >= a) & (df.act < b)], f'HD0 games in dataset {a}-{b}')
h = df[df.hd == 0]
for a, b in ((100, 180), (180, 230), (230, 270), (270, 600)): rep(h[(h.nm >= a) & (h.nm < b)], f'HD0 game length {a}-{b}')
for a, b in ((0, 3), (3, 8), (8, 20), (20, 500)): rep(h[(h.al >= a) & (h.al < b)], f'HD0 mean |lead| {a}-{b}')
rep(h[h.wr > .5], 'HD0 target won'); rep(h[h.wr <= .5], 'HD0 target lost')
# player-level: persistent offsets of the two channels and their covariance
g = df[df.hd == 0].groupby('p').agg(t=('t', 'mean'), o=('o', 'mean'), y=('y', 'first'), n=('t', 'size'), vt=('rt', 'var'), vo=('ro', 'var')); g = g[g.n >= 8]
ct = np.polyfit(g.y, g.t, 1); co = np.polyfit(g.y, g.o, 1); ot = (g.t - ct[1]) / ct[0] - g.y; oo = (g.o - co[1]) / co[0] - g.y
print(f'player level (HD0 games, {len(g)} players): offset var target-only {ot.var() - (g.vt / g.n).mean():.3f}  opp-only {oo.var() - (g.vo / g.n).mean():.3f}  cov {np.cov(ot, oo)[0, 1] - (np.cov(df.rt, df.ro)[0, 1] / g.n).mean():+.3f}')
