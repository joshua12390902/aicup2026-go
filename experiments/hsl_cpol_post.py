"""E11 post-hoc yardstick check (exploratory, NOT the pre-registered test). The pre-registered LightGBM yardstick gave cpol 0.2418 vs
base 0.2513 single-game acc (-0.95 pt -> close), but the raw summed-log-likelihood argmax of the fine-tuned model scored 0.2742, above
both LightGBMs: a tree model on [mean, std] per profile cannot express "argmax over columns" well with 4,800 training games. This script
re-runs the comparison with classifiers that can (multinomial logistic regression on the same features; LightGBM on row-centred
features and on pairwise differences to the row max), same folds, same 6,000 validation-player games (40 target moves each).
Also reports the raw argmax rule for the baseline with the 11 KGS profiles mapped to the 10 classes by a monotone map fitted in-fold.
  python experiments/hsl_cpol_post.py"""
import os, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb
out = 'data_proc/exp/hsl_cpol'; z = np.load(f'{out}/positions.npz'); GI = z['GI']; LP0 = np.load(f'{out}/lp_base.npy'); LP1 = np.load(f'{out}/lp_hsl_cpol.npy')
T = pd.read_pickle('data_proc/kata_gamesB_val.pkl'); pick = pd.concat([g.sample(min(600, len(g)), random_state=0) for _, g in T.groupby('label')]).sample(frac=1, random_state=1)
games = pick['key'].astype(int).values; y_all = pick['label'].astype(int).values; player_all = pick['player'].values
keys, inv = np.unique(GI, return_inverse=True); ng = len(keys); cnt = np.bincount(inv, minlength=ng).astype(np.float32)
lab = pd.Series(y_all, index=games).loc[keys].values; pl = pd.Series(player_all, index=games).loc[keys].values; folds = np.zeros(ng, int)
for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(ng), lab, pl)): folds[te] = f
def feats(LP):
    R = LP.shape[1]; S = np.zeros((ng, R)); np.add.at(S, inv, LP); mean = S / cnt[:, None]; sq = np.zeros((ng, R)); np.add.at(sq, inv, LP ** 2); std = np.sqrt(np.maximum(sq / cnt[:, None] - mean ** 2, 0))
    return mean.astype(np.float32), std.astype(np.float32)
def metrics(P): return (P.argmax(1) == lab).mean(), (np.abs(P.argmax(1) - lab) <= 1).mean(), -np.log(P[np.arange(ng), lab] + 1e-9).mean()
def cv_lr(X, C=1.0):
    oof = np.zeros((ng, 10))
    for f in range(5):
        tr, te = folds != f, folds == f; sc = StandardScaler().fit(X[tr]); m = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), lab[tr]); oof[te] = m.predict_proba(sc.transform(X[te]))
    return metrics(oof)
def cv_gbm(X):
    oof = np.zeros((ng, 10))
    for f in range(5):
        tr, te = folds != f, folds == f; inner = folds == (f + 1) % 5
        b = lgb.train(dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=15, min_data_in_leaf=40, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=1., verbose=-1, num_threads=8),
                      lgb.Dataset(X[tr & ~inner], lab[tr & ~inner]), 3000, valid_sets=[lgb.Dataset(X[tr & inner], lab[tr & inner])], callbacks=[lgb.early_stopping(100, verbose=False)]); oof[te] = b.predict(X[te])
    return metrics(oof)
m0, s0 = feats(LP0); m1, s1 = feats(LP1); lc = np.log(cnt)[:, None]
cen = lambda m: m - m.mean(1, keepdims=True); dmax = lambda m: m - m.max(1, keepdims=True)
print(f'{ng} games, {len(np.unique(pl))} players; chance 0.10')
print('raw argmax (fine-tuned, 10 classes): acc %.4f within-1 %.4f' % ((m1.argmax(1) == lab).mean(), (np.abs(m1.argmax(1) - lab) <= 1).mean()))
# baseline raw rule: argmax profile -> class by in-fold majority (monotone map)
oof = np.zeros(ng, int)
for f in range(5):
    tr, te = folds != f, folds == f; ap = m0.argmax(1); mp = {p: np.bincount(lab[tr & (ap == p)], minlength=10).argmax() if (tr & (ap == p)).sum() else 0 for p in range(11)}; oof[te] = [mp[p] for p in ap[te]]
print('raw argmax (baseline, 11 profiles -> majority class): acc %.4f within-1 %.4f' % ((oof == lab).mean(), (np.abs(oof - lab) <= 1).mean()))
rows = []
for name, X in (('base mean', m0), ('cpol mean', m1), ('base mean+std+logn', np.concatenate([m0, s0, lc], 1)), ('cpol mean+std+logn', np.concatenate([m1, s1, lc], 1)), ('both mean+std+logn', np.concatenate([m0, s0, m1, s1, lc], 1))):
    for C in (0.1, 1.0):
        a, w, l = cv_lr(X, C); rows.append((f'LR C={C:<4}', name, a, w, l))
for name, X in (('base centred mean+std', np.concatenate([cen(m0), s0, lc], 1)), ('cpol centred mean+std', np.concatenate([cen(m1), s1, lc], 1)), ('base dmax mean+std', np.concatenate([dmax(m0), m0.max(1, keepdims=True), s0, lc], 1)), ('cpol dmax mean+std', np.concatenate([dmax(m1), m1.max(1, keepdims=True), s1, lc], 1))):
    a, w, l = cv_gbm(X); rows.append(('LightGBM', name, a, w, l))
print(f'{"classifier":12s} {"features":26s} {"acc":>7s} {"within1":>8s} {"logloss":>8s}')
for r in rows: print(f'{r[0]:12s} {r[1]:26s} {r[2]:7.4f} {r[3]:8.4f} {r[4]:8.4f}')
