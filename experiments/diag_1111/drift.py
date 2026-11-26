"""(1) Is there a trend of the evidence along a player's game order (file order = key)?  (2) within-player, between-game correlation of the target-side
and opponent-side scalar evidence (shared game-time rank or shared game context).  (3) is the label above the evidence for players whose opponents' evidence is widely spread?"""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_q as H
D = H.load('C3'); T = D['T']; z = D['z']; zc = D['zc']; y = z['label'].astype(int); pl = z['player']; fold = z['fold']; key = z['key'].astype(int)
hd = np.nan_to_num(T['hd'].values.astype(float)); ok = hd < 2
pr = np.stack([np.bincount(y[fold != f], minlength=10) / (fold != f).sum() for f in range(5)])
def scal(zz):
    E = np.log(zz['probs'] + 1e-9) - np.log(pr[fold]); x = np.zeros(len(y))
    for f in range(5):
        tr = (fold != f) & ok; A_ = np.c_[E[tr], np.ones(tr.sum())]; w = np.linalg.solve(A_.T @ A_ + 1e-3 * np.eye(11), A_.T @ y[tr]); x[fold == f] = np.c_[E[fold == f], np.ones((fold == f).sum())] @ w
    return x
xt, xo = scal(z), scal(zc)
df = pd.DataFrame(dict(p=pl, y=y, xt=xt, xo=xo, key=key, hd=hd, wr=np.nan_to_num(T['g_final_wr_target'].values.astype(float)), col=T['color'].values.astype(int)))[ok]
df['n'] = df.groupby('p').xt.transform('size'); df = df[df.n >= 8].copy()
for c in ('xt', 'xo'):
    b, a = np.polyfit(df.groupby('p')[c].mean(), df.groupby('p').y.first(), 1) if False else (None, None)
gm = df.groupby('p').agg(xt=('xt', 'mean'), xo=('xo', 'mean'), y=('y', 'first')); bt = np.polyfit(gm.y, gm.xt, 1)[0]; bo = np.polyfit(gm.y, gm.xo, 1)[0]
df['t'] = df.xt / bt; df['o'] = df.xo / bo; df['rt'] = df.t - df.groupby('p').t.transform('mean'); df['ro'] = df.o - df.groupby('p').o.transform('mean')
df['ord'] = df.groupby('p').key.rank(pct=True) - 0.5
print('players', df.p.nunique(), 'games', len(df))
print(f"(1) trend along file order: corr(order, target resid) {np.corrcoef(df['ord'], df.rt)[0, 1]:+.4f}  corr(order, opp resid) {np.corrcoef(df['ord'], df.ro)[0, 1]:+.4f}  slope first->last (classes): target {np.polyfit(df['ord'], df.rt, 1)[0]:+.3f} opp {np.polyfit(df['ord'], df.ro, 1)[0]:+.3f}")
# first vs last third of the file order
e = df[df['ord'] < -1 / 6]; l = df[df['ord'] > 1 / 6]; print(f"    early-third vs late-third mean resid: target {e.rt.mean():+.3f} / {l.rt.mean():+.3f}   opp {e.ro.mean():+.3f} / {l.ro.mean():+.3f}")
for name, s in (('HD0', df.hd == 0), ('HD1', df.hd == 1)):
    t = df[s]; print(f"(2) {name}: within-player corr(target resid, opp resid) {np.corrcoef(t.rt, t.ro)[0, 1]:+.4f}  cov {np.cov(t.rt, t.ro)[0, 1]:+.3f}  var t {t.rt.var():.3f} var o {t.ro.var():.3f}  n {len(t)}")
t = df[df.hd == 0]
for nm, s in (('target won', t.wr > .5), ('target lost', t.wr <= .5)):
    u = t[s]; print(f"    {nm}: mean target resid {u.rt.mean():+.3f}  mean opp resid {u.ro.mean():+.3f}  corr {np.corrcoef(u.rt, u.ro)[0, 1]:+.4f}  n {len(u)}")
# (3) spread of the opponents' evidence within a player vs label minus mean evidence
g = df[df.hd == 0].groupby('p').agg(o=('o', 'mean'), t=('t', 'mean'), so=('o', 'std'), st=('t', 'std'), y=('y', 'first'), n=('o', 'size'), wr=('wr', lambda v: (v > .5).mean())); g = g[g.n >= 8]
co = np.polyfit(g.y, g.o, 1); ct = np.polyfit(g.y, g.t, 1); g['offo'] = g.y - (g.o - co[1]) / co[0]; g['offt'] = g.y - (g.t - ct[1]) / ct[0]
print(f"(3) players {len(g)}: corr(label - opp evidence, sd of opp evidence) {np.corrcoef(g.offo, g.so)[0, 1]:+.4f}; corr(label - target evidence, sd of target evidence) {np.corrcoef(g.offt, g.st)[0, 1]:+.4f}; corr(label - opp evidence, win rate) {np.corrcoef(g.offo, g.wr)[0, 1]:+.4f}; corr(label - target evidence, win rate) {np.corrcoef(g.offt, g.wr)[0, 1]:+.4f}; corr(offo, offt) {np.corrcoef(g.offo, g.offt)[0, 1]:+.4f}")
