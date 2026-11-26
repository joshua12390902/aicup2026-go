"""Are the games of a test question really from ONE player? Label-free check: the spread of per-game features inside a question.
Games of one player share a persistent offset, so their within-question variance is smaller than for games drawn from different players
of the same rank. Compare the test questions with training pseudo-questions built (a) from single players and (b) from different players
of one rank (sizes matched to the test: 5/10/15/20, players/ranks with enough analysed games).
  python experiments/same_player_check.py"""
import numpy as np, pandas as pd
T = pd.concat([pd.read_pickle(t) for t in ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']]).drop_duplicates('key').reset_index(drop=True)
X = pd.read_pickle('data_proc/test_feats/test_table.pkl'); qcol = 'qid' if 'qid' in X.columns else None
if qcol is None: X['qid'] = X['key'].astype(str).str.split('#').str[0]
F = ['t_postmean_exp_rank', 'o_postmean_exp_rank', 'd_post_exp_rank', 't_ll_mean', 't_lp_mean', 't_top1', 'o_ll_mean', 'n_moves', 'g_final_wr_target', 'g_abs_lead_mean', 't_lh1d_mean', 'topen_postmean_exp_rank']
F = [f for f in F if f in T.columns and f in X.columns]; rng = np.random.default_rng(0)
def wv(groups, D):
    V = np.array([D[F].values[i].var(0, ddof=1) for i in groups]); return np.nanmean(V, 0), np.nanstd(V, 0) / np.sqrt(len(V))
tq = [g.values for _, g in pd.Series(np.arange(len(X))).groupby(X['qid'].values)]; sizes = np.array([len(g) for g in tq]); print('test questions', len(tq), 'sizes', dict(zip(*np.unique(sizes, return_counts=True))))
byp = {p: g.values for p, g in pd.Series(np.arange(len(T))).groupby(T['player'].values)}; byr = {r: g.values for r, g in pd.Series(np.arange(len(T))).groupby(T['label'].values)}; lab = T['label'].values
for n in (5, 10, 15):
    te = [g for g in tq if len(g) == n]; ps = [p for p, ii in byp.items() if len(ii) >= n]; single = [rng.choice(byp[p], n, replace=False) for p in ps for _ in range(2)]
    pooled = [rng.choice(byr[lab[byp[p][0]]], n, replace=False) for p in ps for _ in range(2)]  # same rank mix as the single-player questions, games from anywhere in that rank
    a, ea = wv(te, X); b, _ = wv(single, T); c, _ = wv(pooled, T); print(f'\nquestions of {n} games: test {len(te)}, single-player {len(single)}, rank-pooled {len(pooled)}   (within-question variance; position = 0 at single player, 1 at rank-pooled)')
    for j, f in enumerate(F): print(f'  {f:26s} test {a[j]:10.4f} (se {ea[j]:.4f})  single {b[j]:10.4f}  pooled {c[j]:10.4f}  pooled/single {c[j] / b[j]:.3f}  position of test {(a[j] - b[j]) / (c[j] - b[j]) if abs(c[j] - b[j]) > 1e-12 else float("nan"):+.2f}')
