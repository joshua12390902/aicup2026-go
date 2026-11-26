"""E17 (2026-11-11): per-game feature tables from the OPPONENT's point of view ("role swap"). Every row of data_proc/kata_games<T>.pkl is
rebuilt from the same KataGo shard with the colour flipped, so t_* / topen_* ... describe the opponent's moves and o_* the labelled
player's; key / label / player stay those of the original row (the fold of a swapped row is the fold of the labelled player).
Use: a first-level model trained on ordinary rows, applied to a swapped row, estimates the opponent's class GIVEN who they were playing
(e.g. a class-B player crushed by a far stronger account). In an even game the opponent has the labelled player's class, so this is an
opponent evidence channel that knows the context, unlike the 70-feature opponent channel (o_* only).
  python experiments/swap_table.py A B_val B_tr C1 C2 C3 [D1 D2]      -> data_proc/kata_games<T>_swap.pkl (checks the unswapped rebuild against the table)"""
import os, sys, glob, pickle
import numpy as np, pandas as pd
from multiprocessing import Pool
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
os.environ.setdefault('AICUP_PROC', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data_proc/v11'))
from stack_features import game_row, RANK_VALUE
PROF = ['15k', '8k', '6k', '4k', '3k', '2k', '1k', '1d', '3d', '5d', '7d']; assert PROF == sorted(PROF, key=lambda p: RANK_VALUE[p])
_pk = None; _hd = None
def shard(fp):
    global _pk, _hd
    out = []
    for g in pickle.load(open(fp, 'rb')):
        g = dict(g)
        if 'moves' not in g or 'hd' not in g:
            if _pk is None:
                from data import Packed
                _pk = Packed(); _hd = np.load('data_proc/hd.npy')
            g.setdefault('moves', _pk.game(int(g['key']))[0]); g.setdefault('hd', int(_hd[int(g['key'])]))
        c = g['color']; c = (1 if c.strip().upper().startswith('W') else 0) if isinstance(c, str) else int(c)
        g0 = dict(g, color=c); g1 = dict(g, color=1 - c); out.append((game_row(g0, PROF, True), game_row(g1, PROF, True)))
    return out
if __name__ == '__main__':
    for t in sys.argv[1:]:
        T = pd.read_pickle(f'data_proc/kata_games{t}.pkl'); files = sorted(glob.glob(f'data_proc/kata{t}/*.pkl'))
        with Pool(48) as pool: rows = [r for part in pool.map(shard, files) for r in part]
        O = pd.DataFrame([a for a, _ in rows]).set_index('key'); S = pd.DataFrame([b for _, b in rows]).set_index('key')
        keys = T['key'].values; assert set(keys) <= set(O.index), (t, len(set(keys) - set(O.index)))
        O = O.loc[keys]; S = S.loc[keys].reset_index()
        for c in ('t_lp_mean', 't_lh1d_mean', 'o_lh1d_mean', 'tmid_lhd_last_first', 'g_final_wr_target', 'n_moves'):   # the unswapped rebuild must reproduce the table
            a, b = O[c].values.astype(float), T[c].values.astype(float); ok = np.isfinite(a) & np.isfinite(b); assert np.allclose(a[ok], b[ok], atol=1e-5) and ok.mean() > .98, (t, c, np.abs(a[ok] - b[ok]).max())
        assert np.allclose(S['t_lp_mean'].values, T['o_lp_mean'].values, atol=1e-5, equal_nan=True) and (S['color'].values == 1 - T['color'].values.astype(int)).all()
        S = S[[c for c in T.columns if c in S.columns]]; S.to_pickle(f'data_proc/kata_games{t}_swap.pkl'); print(t, S.shape, 'ok (unswapped rebuild equals the table; swapped t_ == table o_)', flush=True)
