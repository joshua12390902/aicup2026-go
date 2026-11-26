"""E20 diagnostic 3 (2026-11-11): which per-game quantity would reduce the error of an n-game question if the question models had it as one more
evidence channel? Gaussian picture of experiments/persistence_mix.py. Base set = what the question models already see per game: the full stacker,
the opponent channel and the two human-SL level estimates (t_postmean_exp_rank, o_postmean_exp_rank). Every other candidate (first-level channels
of experiments/run_channels.sh and every raw per-game feature of the table) is turned into an unbiased measurement of the label and added alone:
the error sd of the best linear mix for n = 5 / 10 / 20 games, relative to the base set. Lists the candidates that help most.
  python experiments/persistence_screen.py C3"""
import os, sys, json
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); G = sys.argv[1] if len(sys.argv) > 1 else 'C3'
z0 = np.load(f'runs/cv_AB{G}d0_v5/oof.npz'); key = z0['key'].astype(int); lab = z0['label'].astype(float); pl = z0['player']
tabs = ['A', 'B_val', 'B_tr', 'C1', 'C2', 'C3'] + (['D1', 'D2'] if G == 'D2' else []); T = pd.concat([pd.read_pickle(f'data_proc/kata_games{t}.pkl') for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index()
M = {}
for r in ('d0_v5', 'o0', 'open0', 'mid0', 'end0', 'hsl0', 'main0', 'tonly0'):
    f = f'runs/cv_AB{G}{r}/oof.npz'
    if os.path.exists(f): M['ch:' + r] = np.load(f)['probs'] @ np.arange(10)
for c in T.columns:
    if c in ('key', 'label', 'player') or T[c].dtype == object: continue
    x = T[c].values.astype(float); x = np.where(np.isfinite(x), x, np.nanmean(x)); M[c] = x
names = list(M); X = np.zeros((len(lab), len(names)))
for j, k in enumerate(names):
    x = M[k]; b, a = np.polyfit(lab, x, 1); X[:, j] = (x - a) / b - lab if abs(b) > 1e-9 else np.nan
ok = np.isfinite(X).all(0) & (np.nanstd(X, 0) < 60); names = [k for k, o in zip(names, ok) if o]; X = X[:, ok]   # drop quantities with (almost) no relation to the label
cnt = pd.Series(pl).value_counts(); big = np.isin(pl, cnt[cnt >= 15].index.values); X = X[big]; p = pl[big]; pid, inv = np.unique(p, return_inverse=True); n = np.bincount(inv)
mean = np.zeros((len(pid), X.shape[1])); np.add.at(mean, inv, X); mean /= n[:, None]; Xc = X - mean[inv]; W = Xc.T @ Xc / (len(X) - len(pid)); Sb = np.cov(mean.T) - W * (1 / n).mean()
idx = {k: i for i, k in enumerate(names)}
def err(chs, k):
    ii = [idx[c] for c in chs]; S = Sb[np.ix_(ii, ii)] + W[np.ix_(ii, ii)] / k; P = np.linalg.pinv(S); one = np.ones(len(ii)); return 1 / np.sqrt(one @ P @ one)
base = ['ch:d0_v5', 'ch:o0', 't_postmean_exp_rank', 'o_postmean_exp_rank']; e0 = {k: err(base, k) for k in (5, 10, 20)}
print(f'{G}: {len(pid)} players; base set {base}: error sd n=5 {e0[5]:.3f} n=10 {e0[10]:.3f} n=20 {e0[20]:.3f}  (full + opponent only: {err(base[:2], 5):.3f} {err(base[:2], 10):.3f} {err(base[:2], 20):.3f})')
rows = [(k, *(err(base + [k], m) / e0[m] - 1 for m in (5, 10, 20)), np.sqrt(max(Sb[idx[k], idx[k]], 0)), np.sqrt(W[idx[k], idx[k]])) for k in names if k not in base]
rows.sort(key=lambda r: r[3]); print(f'{"candidate":28s} {"n=5":>7s} {"n=10":>7s} {"n=20":>7s}  (relative change of the error sd)   offset sd / noise sd of the candidate alone')
for r in rows[:28]: print(f'{r[0]:28s} {r[1]:+7.3f} {r[2]:+7.3f} {r[3]:+7.3f}   {r[4]:.2f} / {r[5]:.2f}')
allc = base + [r[0] for r in rows[:12]]; print('base + the 12 best candidates together:', ' '.join(f'n={m} {err(allc, m) / e0[m] - 1:+.3f}' for m in (5, 10, 20)))
chs = base + [k for k in names if k.startswith('ch:') and k not in base]; print('base + all first-level channels:', ' '.join(f'n={m} {err(chs, m) / e0[m] - 1:+.3f}' for m in (5, 10, 20)))
