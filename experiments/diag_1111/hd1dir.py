"""Do the per-game stackers already handle the direction of handicap-1 games (they see hd1 and color)?  Mean of (label - evidence scalar) by HD x colour,
for the opponent-only stacker and the full stacker; and the same at question level for the blend (single-colour D2 questions)."""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))
import harness_q as H
D = H.load('D2', MODE='es'); T = D['T']; z = D['z']; zc = D['zc']; y = z['label'].astype(int); pl = z['player']; fold = z['fold']
for nm in ('runs/cv_ABD2d0_v5', 'runs/cv_ABD2o0'):
    f = json.load(open(nm + '/meta.json'))['features']; print(nm, len(f), 'features; has color/hd1/hd/hd_signed:', [c in f for c in ('color', 'hd1', 'hd', 'hd_signed')])
hd = np.nan_to_num(T['hd'].values.astype(float)); col = T['color'].values.astype(int); ok = hd < 2
pr = np.stack([np.bincount(y[fold != f], minlength=10) / (fold != f).sum() for f in range(5)])
def pm(zz): return (zz['probs'] * np.arange(10)).sum(1)
df = pd.DataFrame(dict(y=y, hd=hd, col=col, f=pm(z), o=pm(zc)))[ok]
print('per game: mean(label - posterior mean) and mean posterior mean, by handicap x colour (0 = Black)')
print(df.assign(rf=df.y - df.f, ro=df.y - df.o).groupby(['hd', 'col']).agg(n=('y', 'size'), label=('y', 'mean'), full=('f', 'mean'), opp=('o', 'mean'), res_full=('rf', 'mean'), res_opp=('ro', 'mean')).round(3).to_string())
# question level, blend
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; ld = lambda n: (np.load(f'{O}/{n}_D2k0_q0esRD2.npy') + np.load(f'{O}/{n}N_D2k0_q0esRD2.npy')) / 2; ldm = lambda n: (np.load(f'{O}/{n}_D2mt0k0_q0esRD2.npy') + np.load(f'{O}/{n}N_D2mt0k0_q0esRD2.npy')) / 2
B = .5 * ld('gbm') + .25 * ld('set') + .25 * ldm('set'); qy = D['qy']; Q = D['Q']; r = qy - (B * np.arange(10)).sum(1); sc = scores(decide(B), qy)
hs = np.where(hd == 1, np.where(col == 0, 1., -1.), 0.); sh = np.array([hs[ii].mean() for _, ii in Q]); qc = np.array([col[ii].mean() for _, ii in Q])
print('\nquestion level (D2 single-colour, d1qm form): residual label - posterior mean by signed HD1 share (+ = player is Black = lower-ranked side)')
for a, b in ((-1.01, -.6), (-.6, -.3), (-.3, -.05), (-.05, .05), (.05, .3), (.3, .6), (.6, 1.01)):
    m = (sh > a) & (sh <= b); print(f'  signed share ({a:+.2f}, {b:+.2f}]: n {m.sum():5d}  residual {r[m].mean():+.3f} (se {r[m].std() / np.sqrt(max(m.sum(), 1)):.3f})  score {sc[m].mean():.3f}  mean label {qy[m].mean():.2f}')
print('corr(residual, signed share)', np.corrcoef(r, sh)[0, 1].round(4), '| by size', [np.corrcoef(r[D['qn'] == k], sh[D['qn'] == k])[0, 1].round(3) for k in (5, 10, 15, 20)])
