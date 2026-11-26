"""Fair test of fixed vs random NN symmetry: the same 4,800 validation-player games, a per-game LightGBM retrained from scratch on each feature version
(same folds over players, same CNN logits, only the KataGo features differ), several seeds, paired by player."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from stack_features import build_table
from stack import add_cnn
from common import decide, NUM_CLASSES
from agg_compare import scores
cv = 'runs/cv_AB_v5'; prof = ['15k','8k','6k','4k','3k','2k','1k','1d','3d','5d','7d']
M = json.load(open(f'{cv}/meta.json')); z = np.load(f'{cv}/oof.npz'); fold_of = dict(zip(z['key'].tolist(), z['fold'].tolist())); known = set(z['key'].tolist())
new, _ = build_table(['data_proc/exp/kataF_valA'], prof, []); new = new[new['key'].isin(known)].reset_index(drop=True)
old = pd.read_pickle('data_proc/kata_gamesAx.pkl').set_index('key').loc[new['key']].reset_index(); logits = {}
for p in M['cnn']:
    c = np.load(p); L = c['logits']; logits.update({int(k): L[i] for i, k in enumerate(c['key'])})
C = np.stack([logits[int(k)] for k in new['key']])
for d in (new, old): add_cnn(d, C)
y = new['label'].values.astype(int); f = np.array([fold_of[int(k)] for k in new['key']]); player = new['player'].values; feats = M['features']; print(len(new), 'games', len(feats), 'features', flush=True)
def cvfit(df, seeds=5):
    X = df[feats].values.astype(np.float32); P = np.zeros((len(df), NUM_CLASSES))
    for k in range(5):
        tr = f != k; te = f == k; pls = np.unique(player[tr])
        for s in range(seeds):
            inner = np.random.default_rng(1000 * k + s).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(player, inner); A = tr & ~isin; B = tr & isin
            b = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.03, num_leaves=15, min_data_in_leaf=30, feature_fraction=.5, bagging_fraction=.8, bagging_freq=1, lambda_l2=5., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(X[A], y[A]), 2000, valid_sets=[lgb.Dataset(X[B], y[B])], callbacks=[lgb.early_stopping(60, verbose=False)]); P[te] += b.predict(X[te]) / seeds
    return P
Po, Pn = cvfit(old), cvfit(new); ll = lambda P: -np.log(P[np.arange(len(y)), y] + 1e-9)
print(f'single game: logloss random {ll(Po).mean():.4f} fixed {ll(Pn).mean():.4f}; acc random {(Po.argmax(1)==y).mean():.4f} fixed {(Pn.argmax(1)==y).mean():.4f}')
pp = np.unique(player); idx = {p: np.flatnonzero(player == p) for p in pp}; qy = np.array([y[idx[p][0]] for p in pp])
pri = np.bincount(y, minlength=NUM_CLASSES) / len(y)
def q(P, T):
    ev = np.log(P + 1e-9) - np.log(pri); Z = np.stack([ev[idx[p]].mean(0) / T + np.log(pri) for p in pp]); Z -= Z.max(1, keepdims=True); Q = np.exp(Z); return Q / Q.sum(1, keepdims=True)
r = np.random.default_rng(0); dl = np.array([ll(Pn)[idx[p]].mean() - ll(Po)[idx[p]].mean() for p in pp]); b = [dl[r.integers(0, len(dl), len(dl))].mean() for _ in range(2000)]; print(f'logloss fixed - random, per player {dl.mean():+.4f} [{np.percentile(b,2.5):+.4f}, {np.percentile(b,97.5):+.4f}]')
for T in (1.0, 0.7, 0.5, 0.4):
    Sn, So = scores(decide(q(Pn, T)), qy), scores(decide(q(Po, T)), qy); d = Sn - So; b = [d[r.integers(0, len(d), len(d))].mean() for _ in range(2000)]; print(f'n=4 questions T={T}: random {So.mean():.4f} fixed {Sn.mean():.4f}  diff {d.mean():+.4f} [{np.percentile(b,2.5):+.4f}, {np.percentile(b,97.5):+.4f}]', flush=True)
