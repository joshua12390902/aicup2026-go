"""E20 diagnostic 4 (2026-11-11): is the information of the extra evidence channels extractable at the QUESTION level by a plain linear model?
Evaluation questions = those of the harness (C3 pipeline 0, mode e, folds by player). For every evaluation fold: training questions drawn from the
other folds' players (6 per player, sizes 5/10/15/20 truncated by availability), features = per-channel mean over the question's games of the
expected class (and the same times 5/n, so the weights may depend on the size), ridge regression on the label. Reports the RMSE of the predicted
class on the evaluation questions by size for several channel sets. A lower RMSE with the extra channels = real information that the question
models could use; the fitted value is also saved as a candidate feature (data_proc/exp/linagg_<set>.npy).
  python experiments/linagg.py"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'experiments'))
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from sklearn.linear_model import Ridge
G = 'C3'; z = np.load(f'runs/cv_AB{G}d0_v5/oof.npz'); key = z['key'].astype(int); lab = z['label'].astype(int); pl = z['player']; fold = z['fold']
tabs = ['A', 'B_val', 'B_tr', 'C1', 'C2', 'C3']; T = pd.concat([pd.read_pickle(f'data_proc/kata_games{t}.pkl') for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index(); hd = np.nan_to_num(T['hd'].values.astype(float))
CH = {'full': np.load(f'runs/cv_AB{G}d0_v5/oof.npz')['probs'] @ np.arange(10), 'opp': np.load(f'runs/cv_AB{G}o0/oof.npz')['probs'] @ np.arange(10), 'TP': np.nan_to_num(T['t_postmean_exp_rank'].values.astype(float)), 'OP': np.nan_to_num(T['o_postmean_exp_rank'].values.astype(float)),
      'WR': np.nan_to_num(T['g_final_wr_target'].values.astype(float), nan=.5), 'NM': T['n_moves'].values.astype(float), 'HD1': (hd == 1).astype(float), 'COL': T['color'].values.astype(float)}
for r in ('open0', 'mid0', 'end0', 'hsl0', 'main0', 'tonly0'): CH[r] = np.load(f'runs/cv_AB{G}{r}/oof.npz')['probs'] @ np.arange(10)
by = {int(p): g.values for p, g in pd.Series(np.arange(len(lab))).groupby(pl)}; byE = {p: ii[hd[ii] < 2] for p, ii in by.items()}; py = {p: int(lab[ii[0]]) for p, ii in by.items()}; pf = {p: int(fold[ii[0]]) for p, ii in by.items()}
rq = np.random.default_rng(0); Q = [(p, rq.choice(byE[p], min(int(rq.choice([5, 10, 15, 20])), len(byE[p])), replace=False)) for p in sorted(by) if len(byE[p]) >= 5 for _ in range(2)]
qs = np.load('data_proc/exp/qbig/q_k0_q0e.npz'); qy = np.array([py[p] for p, _ in Q]); assert (qs['qy'] == qy).all(); qn = np.array([len(i) for _, i in Q]); qf = np.array([pf[p] for p, _ in Q])
r = np.random.default_rng(1); TR = [(p, r.choice(ii, min(int(r.choice([5, 10, 15, 20])), len(ii)), replace=False)) for p, ii in by.items() for _ in range(6)]
ty = np.array([py[p] for p, _ in TR]); tf = np.array([pf[p] for p, _ in TR]); tn = np.array([len(i) for _, i in TR])
def feats(qs_, chs):
    M = np.array([[CH[c][i].mean() for c in chs] for _, i in qs_]); n = np.array([len(i) for _, i in qs_])[:, None]; return np.concatenate([M, M * (5 / n), 5 / n], 1)
SETS = {'full + opp': ['full', 'opp'], 'base: full + opp + TP + OP + win + length + hd1 + colour': ['full', 'opp', 'TP', 'OP', 'WR', 'NM', 'HD1', 'COL'], 'base + open / mid / end': ['full', 'opp', 'TP', 'OP', 'WR', 'NM', 'HD1', 'COL', 'open0', 'mid0', 'end0'],
        'base + hsl / main / tonly': ['full', 'opp', 'TP', 'OP', 'WR', 'NM', 'HD1', 'COL', 'hsl0', 'main0', 'tonly0'], 'base + all six channels': ['full', 'opp', 'TP', 'OP', 'WR', 'NM', 'HD1', 'COL', 'open0', 'mid0', 'end0', 'hsl0', 'main0', 'tonly0']}
res = {}
for name, chs in SETS.items():
    Fq, Ft = feats(Q, chs), feats(TR, chs); mu, sd = Ft.mean(0), Ft.std(0) + 1e-9; pred = np.zeros(len(Q))
    for fd in range(5):
        m = Ridge(alpha=1.0).fit((Ft[tf != fd] - mu) / sd, ty[tf != fd]); pred[qf == fd] = m.predict((Fq[qf == fd] - mu) / sd)
    res[name] = pred; print(f'{name:58s} RMSE all {np.sqrt(((pred - qy) ** 2).mean()):.4f} | ' + ' '.join(f'n{n} {np.sqrt(((pred - qy)[qn == n] ** 2).mean()):.4f}' for n in (5, 10, 15, 20)), flush=True)
b = res['base: full + opp + TP + OP + win + length + hd1 + colour']
for name in list(SETS)[2:]: print(f'  {name}: RMSE relative to base ' + ' '.join(f'n{n} {np.sqrt(((res[name] - qy)[qn == n] ** 2).mean()) / np.sqrt(((b - qy)[qn == n] ** 2).mean()) - 1:+.3f}' for n in (5, 10, 15, 20)))
np.save('data_proc/exp/linagg_base.npy', b); np.save('data_proc/exp/linagg_all.npy', res['base + all six channels'])
