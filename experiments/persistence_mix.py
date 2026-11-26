"""E20 diagnostic 2 (2026-11-11): best linear mix of evidence channels for an n-game question under a Gaussian picture.
Every channel's expected class is turned into an unbiased per-game measurement of the label (experiments/persistence.py). Over the players with
>= 15 games: S_off = covariance of the player offsets between channels (sampling noise removed), S_noise = within-player covariance of the per-game
residuals. For n games the minimum-variance unbiased mix has weights w ~ inv(S_off + S_noise / n) 1 and error sd 1 / sqrt(1' inv(.) 1).
Prints the error sd of several channel sets for n = 1, 5, 10, 20, inf: how much the extra channels could reduce the error of long questions.
  python experiments/persistence_mix.py C3"""
import os, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); G = sys.argv[1] if len(sys.argv) > 1 else 'C3'; runs = [r for r in ('d0_v5', 'n0', 'o0', 'tonly0', 'open0', 'mid0', 'end0', 'hsl0', 'main0') if os.path.exists(f'runs/cv_AB{G}{r}/oof.npz')]
Z = {r: np.load(f'runs/cv_AB{G}{r}/oof.npz') for r in runs}; z0 = Z[runs[0]]; lab = z0['label'].astype(float); pl = z0['player']; hd = None
R = {}
for r, z in Z.items(): E = z['probs'] @ np.arange(10); b, a = np.polyfit(lab, E, 1); R[r] = (E - a) / b - lab
D = pd.DataFrame(R); D['p'] = pl; cnt = D.p.value_counts(); D = D[D.p.isin(cnt[cnt >= 15].index)]
g = D.groupby('p'); m = g.mean(); n = g.size(); W = sum((len(x) - 1) * x.drop(columns='p').cov().values for _, x in g) / (len(D) - len(n))   # pooled within-player covariance
Sb = m.cov().values - W * (1 / n).mean(); Sb = (Sb + Sb.T) / 2; idx = {r: i for i, r in enumerate(m.columns)}
def err(chs, k):
    ii = [idx[c] for c in chs]; S = Sb[np.ix_(ii, ii)] + (W[np.ix_(ii, ii)] / k if np.isfinite(k) else 0); P = np.linalg.pinv(S); one = np.ones(len(ii)); w = P @ one / (one @ P @ one); return 1 / np.sqrt(one @ P @ one), w
sets = {'full stacker alone': ['d0_v5'], 'full + opponent (the two channels the question models have)': ['d0_v5', 'o0'], 'target-only + opponent': ['tonly0', 'o0'], 'open + mid + end + opponent': ['open0', 'mid0', 'end0', 'o0'],
        'hsl + main + opponent': ['hsl0', 'main0', 'o0'], 'full + opponent + open + mid + end': ['d0_v5', 'o0', 'open0', 'mid0', 'end0'], 'full + opponent + hsl + main': ['d0_v5', 'o0', 'hsl0', 'main0'], 'all channels': [r for r in runs if r != 'n0']}
print(f'{G}: {len(n)} players with >= 15 games; offset sd per channel:', {r: round(float(np.sqrt(max(Sb[i, i], 0))), 3) for r, i in idx.items()})
C = Sb / np.sqrt(np.outer(np.diag(Sb), np.diag(Sb))); print('offset correlations (noise removed):'); print(pd.DataFrame(C, index=m.columns, columns=m.columns).round(2).to_string())
print(f'{"channel set":62s} ' + ' '.join(f'{"n=" + str(k):>7s}' for k in (1, 5, 10, 20, 'inf')))
for name, chs in sets.items():
    if all(c in idx for c in chs): print(f'{name:62s} ' + ' '.join(f'{err(chs, k)[0]:7.3f}' for k in (1, 5, 10, 20, np.inf)) + '   weights at n=20: ' + ' '.join(f'{c}={w:+.2f}' for c, w in zip(chs, err(chs, 20)[1])))
