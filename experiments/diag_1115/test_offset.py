"""E29 diagnostic after the first public score (2026-11-15): on the test set the confidently identified opponents carry labels about 0.12 classes above what the
training relation predicts from our own (identity-free) prediction of the player. Is that because our prediction is low, or because the relation differs on test?
Label-free decomposition: condition on the LABEL OF THE IDENTIFIED OPPONENT (a training label in both cases) and compare what the two KataGo stackers say about
the same games in training (out-of-fold) and on test: the own-side full stacker (expected class of the game's own player from the own side's play) and the
opponent-side stacker (expected class of the own player from the OPPONENT's play in that game). Even games, largest player posterior > 0.9, identity network t2.
  python test_offset.py [GROUP=D1]"""
import os, sys, json, glob
import numpy as np, pandas as pd, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); G = sys.argv[1] if len(sys.argv) > 1 else 'D1'; o = np.load('data_proc/exp/idnet/oid_t2w.npz'); g = np.load('data_proc/v11/games.npz'); idx = o['idx']; plab = o['plab']; K = np.arange(10)
z = np.load(f'runs/cv_AB{G}d0_v5/oof.npz'); zo = np.load(f'runs/cv_AB{G}o0/oof.npz'); key = z['key'].astype(np.int64); pos = np.full(int(max(idx.max(), key.max())) + 1, -1); pos[idx] = np.arange(len(idx)); r = pos[key]; ok = r >= 0
hd = g['hd'][key]; col = g['color'][key]; conf = np.zeros(len(key)); top = np.zeros(len(key), int); conf[ok] = o['topp'][r[ok], 0]; top[ok] = o['topi'][r[ok], 0]; Eo = z['probs'] @ K; Ep = zo['probs'] @ K; y = z['label'].astype(int)
tt = pd.read_pickle('data_proc/test_feats/test_table.pkl'); tk = o['test_key'].astype(str); tt = tt.set_index('key').loc[list(tk)].reset_index()
def first(d):
    m = json.load(open(d + '/meta.json')); X = tt.reindex(columns=m['features']).values.astype(np.float32); return np.mean([lgb.Booster(model_file=f).predict(X) for f in sorted(glob.glob(d + '/model*.txt'))], 0)
To = first(f'runs/cv_AB{G}d0_v5') @ K; Tp = first(f'runs/cv_AB{G}o0') @ K; th = tt['hd'].values.astype(int); tc = tt['color'].values.astype(int); tconf = o['test_topp_f'][0][:, 0]; ttop = o['test_topi_f'][0][:, 0].astype(int)
print(f'group {G}: training games {len(key)} (out-of-fold stackers), test games {len(tk)}; even games with largest player posterior > 0.9: training {int(((conf > .9) & (hd == 0)).sum())}, test {int(((tconf > .9) & (th == 0)).sum())}')
print('by the label of the identified opponent: expected own class from the OWN side\'s play / from the OPPONENT side\'s play;  training -> test (difference)')
rows = []
for c in range(10):
    m = (conf > .9) & (hd == 0) & (plab[top] == c); mt = (tconf > .9) & (th == 0) & (plab[ttop] == c)
    if mt.sum() >= 20: rows.append((mt.sum(), To[mt].mean() - Eo[m].mean(), Tp[mt].mean() - Ep[m].mean(), To[mt].std() / np.sqrt(mt.sum()))); print(f'   opponent label {c}: own side {Eo[m].mean():.3f} -> {To[mt].mean():.3f} ({To[mt].mean() - Eo[m].mean():+.3f}) | opponent side {Ep[m].mean():.3f} -> {Tp[mt].mean():.3f} ({Tp[mt].mean() - Ep[m].mean():+.3f}) | n test {mt.sum()} | true own label in training {y[m].mean():.3f}')
R = np.array(rows); w = R[:, 0] / R[:, 0].sum(); print(f'weighted over the opponent labels (test weights): own-side stacker test - training {np.sum(w * R[:, 1]):+.3f} +- {np.sqrt(np.sum(w ** 2 * R[:, 3] ** 2)):.3f}; opponent-side stacker {np.sum(w * R[:, 2]):+.3f}')
# the same without conditioning on identification: all even games, by colour
for c in (0, 1): print(f'all even games, player {"Black" if c == 0 else "White"}: own-side minus opponent-side expected class: training {np.mean((Eo - Ep)[(hd == 0) & (col == c)]):+.3f}, test {np.mean((To - Tp)[(th == 0) & (tc == c)]):+.3f}')
