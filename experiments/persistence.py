"""E20 diagnostic (2026-11-11): how persistent is the error of each first-level evidence channel across a player's games?
For every stacker run: expected class E of the out-of-fold probabilities, turned into an unbiased measurement of the label by inverting the fit E ~ a + b label
(b < 1 is the shrinkage of a weak channel), residual r = (E - a) / b - label. Players with >= 15 even / no-komi games: offset sd = sd of the player means (sampling noise removed), noise sd = within-player
sd. The error of an n-game mean is sqrt(offset^2 + noise^2 / n): a channel with a small offset is worth more in long questions than its
single-game accuracy says. Also the correlation of the player offsets between channels (a common factor cannot be averaged away by mixing).
  python experiments/persistence.py C3 d0_v5 o0 open0 mid0 end0 hsl0 main0 tonly0"""
import os, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); G = sys.argv[1]; runs = sys.argv[2:]
Z = {r: np.load(f'runs/cv_AB{G}{r}/oof.npz') for r in runs if os.path.exists(f'runs/cv_AB{G}{r}/oof.npz')}; z0 = next(iter(Z.values())); lab = z0['label'].astype(float); pl = z0['player']
cnt = pd.Series(pl).value_counts(); big = np.isin(pl, cnt[cnt >= 15].index.values); M = {}
print(f'{G}: {len(lab)} games, {big.sum()} from {int((cnt >= 15).sum())} players with >= 15 games')
print(f'{"channel":10s} {"acc":>6s} {"slope":>6s} {"offset":>7s} {"noise":>6s} | error of an n-game mean: n=1 n=5 n=10 n=20 n=inf')
for r, z in Z.items():
    assert (z['key'] == z0['key']).all(); E = z['probs'] @ np.arange(10); b, a = np.polyfit(lab, E, 1); res = (E - a) / b - lab   # E ~ a + b label (b < 1: shrinkage of a weak channel); (E - a) / b is the unbiased measurement of the label
    d = pd.DataFrame(dict(p=pl[big], r=res[big])); g = d.groupby('p').r; m, v, n = g.mean(), g.var(), g.size(); off2 = m.var() - (v / n).mean(); noise2 = v.mean(); M[r] = m
    print(f'{r:10s} {(z["probs"].argmax(1) == lab).mean():6.3f} {b:6.2f} {np.sqrt(max(off2, 0)):7.3f} {np.sqrt(noise2):6.3f} | ' + ' '.join(f'{np.sqrt(max(off2, 0) + noise2 / k):.3f}' for k in (1, 5, 10, 20)) + f' {np.sqrt(max(off2, 0)):.3f}')
C = pd.DataFrame(M).corr(); print('correlation of the player offsets between channels (player means of the residuals; includes sampling noise):'); print(C.round(2).to_string())
