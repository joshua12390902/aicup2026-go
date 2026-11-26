"""What explains the persistent per-player offset (the player's games look systematically stronger/weaker than the label)?
Players with >= 12 analysed games. Per-game estimates: stacker OOF expected rank, human-SL posterior rank of the target's moves
(t_postmean_exp_rank) and of the opponent's moves (o_postmean_exp_rank), final winrate of the target (g_final_wr_target), handicap.
(1) noise / persistent-offset decomposition of each estimate; (2) player-level regressions of the label on the pooled estimates;
(3) what correlates with the stacker's player offset.   python experiments/offset_analysis.py"""
import numpy as np, pandas as pd
T = pd.concat([pd.read_pickle(t) for t in ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']]).drop_duplicates('key').set_index('key')
z = np.load('runs/cv_ABa0_v5/oof.npz'); D = T.loc[z['key']].reset_index(); D['e'] = (z['probs'] * np.arange(10)).sum(1); D['y'] = z['label'].astype(int); D['p'] = z['player']
D['t'] = D['t_postmean_exp_rank']; D['o'] = D['o_postmean_exp_rank']; D['win'] = (D['g_final_wr_target'] > 0.5).astype(float); D['wr'] = D['g_final_wr_target']; D['gap'] = D['t'] - D['o']; D['hd0'] = (D['hd'] == 0).astype(float)
n = D.groupby('p').size(); B = D[D.p.isin(n[n >= 12].index) & D[['t', 'o', 'wr']].notna().all(1)]; G = B.groupby('p'); yy = G.y.first(); nn = G.size(); print(len(yy), 'players with >= 12 games,', len(B), 'games, mean', round(nn.mean(), 1))
print('\n(1) per-game estimate -> label units: per-game noise sd, persistent player offset sd, sd of the player estimate at n games')
for name in ('e', 't', 'o'):
    slope = np.polyfit(B.y, B[name], 1)[0]; m = G[name].mean(); w = G[name].var(); res = m - np.polyval(np.polyfit(yy, m, 1), yy); vw = w.mean(); vb = max(res.var() - (w / nn).mean(), 0)
    print(f'  {name}: slope {slope:.3f}; noise {vw ** .5 / abs(slope):.2f}; offset {vb ** .5 / abs(slope):.2f}; offset = noise of {vw / max(vb, 1e-9):.1f} games; n=5 {(vb + vw / 5) ** .5 / abs(slope):.2f}  n=10 {(vb + vw / 10) ** .5 / abs(slope):.2f}  n=20 {(vb + vw / 20) ** .5 / abs(slope):.2f}  inf {vb ** .5 / abs(slope):.2f}')
print('\n(2) label regressed on player means (all games of the player): residual sd in ranks, R2')
M = G[['e', 't', 'o', 'win', 'wr', 'gap', 'hd_signed', 'hd0', 'n_moves']].mean(); M['y'] = yy
def reg(cols):
    X = np.column_stack([M[c] for c in cols] + [np.ones(len(M))]); b = np.linalg.lstsq(X, M.y.values, rcond=None)[0]; r = M.y.values - X @ b; return r.std(), 1 - r.var() / M.y.var(), b
for cols in (['t'], ['o'], ['t', 'o'], ['t', 'o', 'win'], ['t', 'o', 'wr'], ['t', 'o', 'win', 'hd_signed'], ['e'], ['e', 'o'], ['e', 'win'], ['e', 'o', 'win'], ['e', 't', 'o', 'win', 'hd_signed', 'n_moves']):
    s, r2, b = reg(cols); print(f'  {"+".join(cols):28s} residual sd {s:.3f}  R2 {r2:.4f}  coef {np.round(b[:-1], 3).tolist()}')
print('\n(3) correlation of the stacker player offset (mean e minus trend of the label) with player means')
res = M.e - np.polyval(np.polyfit(M.y, M.e, 1), M.y)
for c in ('win', 'wr', 'gap', 'o', 't', 'hd_signed', 'hd0', 'n_moves'): print(f'  {c:10s} r = {np.corrcoef(res, M[c])[0, 1]:+.3f}')
print('  win rate by label:', M.groupby('y').win.mean().round(3).to_dict()); print('  mean (target - opponent) human-SL rank by label:', M.groupby('y').gap.mean().round(2).to_dict()); print('  sd over players of the win rate', round(M.win.std(), 3), '; binomial sd expected at this n if everyone were at 50%:', round((0.25 / nn.mean()) ** .5, 3))
