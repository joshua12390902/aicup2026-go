"""Rebuild the evaluation questions of experiments/qset_big.py 0 0 e C3 (verified against the cached qy/qp/qn) and return per-question game rows."""
import os, sys, json, numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import NUM_CLASSES, decide
from agg_compare import scores
def load(TAG='C3', K=0, seed=0, MODE='e'):
    tabs = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl'] + [f'data_proc/kata_games{t}.pkl' for t in {'C3': ('C1', 'C2', 'C3'), 'D1': ('C1', 'C2', 'C3', 'D1'), 'D2': ('C1', 'C2', 'C3', 'D1', 'D2')}[TAG]]
    z = np.load(f'runs/cv_AB{TAG}d{K}_v5/oof.npz'); zc = np.load(f'runs/cv_AB{TAG}o{K}/oof.npz'); key = z['key'].astype(int)
    T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index()
    hd = np.nan_to_num(T['hd'].values.astype(float)); col = T['color'].values.astype(int); player = z['player']; y = z['label'].astype(int)
    by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; HD1 = hd < 2; byE = {p: ii[HD1[ii]] for p, ii in by.items()}
    rq = np.random.default_rng(seed)
    if 's' in MODE:
        Q = []
        for p in sorted(by):
            for _ in range(2):
                c = int(rq.integers(0, 2)); jj = byE[p][col[byE[p]] == c]; jj = jj if len(jj) >= 5 else byE[p][col[byE[p]] == 1 - c]
                if len(jj) >= 5: Q.append((p, rq.choice(jj, min(int(rq.choice([5, 10, 15, 20])), len(jj)), replace=False)))
    else: Q = [(p, rq.choice(byE[p], min(int(rq.choice([5, 10, 15, 20])), len(byE[p])), replace=False)) for p in sorted(by) if len(byE[p]) >= 5 for _ in range(2)]
    py = {p: int(y[ii[0]]) for p, ii in by.items()}; qy = np.array([py[p] for p, _ in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q])
    suf = MODE + ('' if TAG == 'C3' else 'R' + TAG); f = f'data_proc/exp/qbig/q_k{K}_q{seed}{suf}.npz'
    if os.path.exists(f): s = np.load(f); assert (s['qy'] == qy).all() and (s['qp'] == qp).all() and (s['qn'] == qn).all(), 'questions differ from the cached run'
    return dict(T=T, z=z, zc=zc, Q=Q, qy=qy, qp=qp, qn=qn, by=by, py=py)
def fam(n, t='', K=0, seed=0, suf='e'):
    O = 'data_proc/exp/qbig'; return (np.load(f'{O}/{n}_{t}k{K}_q{seed}{suf}.npy') + np.load(f'{O}/{n}N_{t}k{K}_q{seed}{suf}.npy')) / 2
