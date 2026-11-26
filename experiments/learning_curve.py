"""Learning curve of the first-level stacker: each player's KataGo-analysed games subsampled to 50% / 75% (at least 1) versus all of them
(runs/cv_ABa0_v5, all-moves CNN logits). OOF single-game accuracy and logloss on the games common to all three runs (the 50% subset), player
bootstrap; plus a crude question proxy: evidence (log p - log fold prior) averaged over each player's common games, decide, metric.
Says whether analysing more games per player (KataGo round C) is worth the GPU hours.
  python experiments/learning_curve.py --make     # writes data_proc/exp/lc_50.pkl, lc_75.pkl
  python experiments/learning_curve.py            # evaluates runs/cv_LC50, runs/cv_LC75 against runs/cv_ABa0_v5"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd
from common import decide
from agg_compare import scores
TABS = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']
if '--make' in sys.argv:
    T = pd.concat([pd.read_pickle(t) for t in TABS]).drop_duplicates('key').reset_index(drop=True); rng = np.random.default_rng(0); order = rng.permutation(len(T)); T = T.iloc[order].reset_index(drop=True)
    rank = T.groupby('player').cumcount(); n = T.groupby('player')['key'].transform('size')
    for f in (0.5, 0.75):
        keep = rank < np.maximum(1, np.round(f * n)); S = T[keep].sort_values('key').reset_index(drop=True); S.to_pickle(f'data_proc/exp/lc_{int(f * 100)}.pkl')
        print(f'lc_{int(f * 100)}: {len(S)} games of {len(T)}, {S.player.nunique()} players, games/player median {S.groupby("player").size().median()}', flush=True)
    sys.exit()
def oof(cv):
    z = np.load(cv + '/oof.npz'); M = json.load(open(cv + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)])
    return pd.DataFrame({'key': z['key'].astype(int), 'y': z['label'].astype(int), 'player': z['player']}), z['probs'], np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']])
R = {'100': oof('runs/cv_ABa0_v5'), '75': oof('runs/cv_LC75'), '50': oof('runs/cv_LC50')}
common = R['50'][0]['key'].values; print(len(common), 'common games', flush=True)
def boot(player, a, b, it=2000):
    pp = np.unique(player); idx = {p: np.flatnonzero(player == p) for p in pp}; r = np.random.default_rng(0); o = []
    for _ in range(it):
        ii = np.concatenate([idx[p] for p in r.choice(pp, len(pp))]); o.append(a[ii].mean() - b[ii].mean())
    return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
out = {}
for k, (d, P, E) in R.items():
    pos = pd.Series(np.arange(len(d)), index=d['key'].values).loc[common].values; d, P, E = d.iloc[pos].reset_index(drop=True), P[pos], E[pos]
    acc = (P.argmax(1) == d.y.values).astype(float); ll = -np.log(P[np.arange(len(d)), d.y.values] + 1e-9)
    Q = d.groupby('player').indices; qp = []; qy = []; qs = []
    for p, ii in Q.items():
        if len(ii) < 3: continue
        qp.append(p); qy.append(d.y.values[ii[0]]); qs.append(E[ii].mean(0))
    qs = np.array(qs); qy = np.array(qy); sc = scores(decide(np.exp(qs - qs.max(1, keepdims=True)) / np.exp(qs - qs.max(1, keepdims=True)).sum(1, keepdims=True)), qy)
    out[k] = (d.player.values, acc, ll, np.array(qp), sc); print(f'{k:>4s}%: single-game acc {acc.mean():.4f} logloss {ll.mean():.4f}; player-pooled ({len(qy)} players >= 3 common games) metric {sc.mean():.4f}', flush=True)
for a, b in [('75', '50'), ('100', '75'), ('100', '50')]:
    print(f'{a} - {b}: acc {boot(out[a][0], out[a][1], out[b][1])}  logloss {boot(out[a][0], out[a][2], out[b][2])}  pooled {boot(out[a][3], out[a][4], out[b][4])}', flush=True)
