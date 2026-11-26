"""Is the train/test difference label shift only? Adversarial validation (training games vs test games, 337 per-game features without the
CNN logits, handicap >= 2 games removed from the training side because the test has none) with the training games re-weighted to a
hypothesised test class mix: as is (natural), balanced, and the MAP-EM estimate of experiments/prior_fit.py. If a class mix explains the
difference the weighted AUC drops to about 0.5; what remains is covariate shift. Folds by player (train) / question (test).
  python experiments/adv_mix.py"""
import sys, os, json, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
tabs = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl'] + [f'data_proc/kata_gamesC{i}.pkl' for i in (1, 2, 3)]
T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key'); T = T[T['hd'] < 2].reset_index(drop=True); X = pd.read_pickle('data_proc/test_feats/test_table.pkl').reset_index(drop=True)
cols = [c for c in json.load(open('runs/cv_ABC3d0_v5/meta.json'))['features'] if not c.startswith('cnn') and c in X.columns]; print(len(T), 'training games (hd < 2),', len(X), 'test games,', len(cols), 'features', flush=True)
F = np.concatenate([T[cols].values, X[cols].values]).astype(np.float32); lab = np.r_[np.zeros(len(T)), np.ones(len(X))]; cls = T['label'].values.astype(int); share = np.bincount(cls, minlength=10) / len(T)
grp = np.r_[T['player'].values.astype(np.int64), 10 ** 9 + pd.factorize(X['key'].str.split('#').str[0])[0]]; fold = pd.factorize(grp)[0] % 5
MIX = {'as is (natural)': share, 'balanced': np.full(10, .1), 'MAP-EM estimate': np.array([11.2, 10.7, 13.1, 8.0, 11.4, 8.4, 9.5, 10.0, 9.2, 8.4]) / 100}
for name, mix in MIX.items():
    w = np.r_[(mix / share)[cls], np.ones(len(X))]; w[:len(T)] *= len(X) / w[:len(T)].sum(); pr = np.zeros(len(F)); imp = np.zeros(len(cols))
    for k in range(5):
        tr = fold != k; m = lgb.train(dict(objective='binary', learning_rate=.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=.5, bagging_fraction=.8, bagging_freq=1, lambda_l2=5., verbose=-1, num_threads=4, seed=k), lgb.Dataset(F[tr], lab[tr], weight=w[tr]), 300); pr[~tr] = m.predict(F[~tr]); imp += m.feature_importance('gain')
    top = np.argsort(-imp)[:8]; print(f'{name:16s}: weighted AUC {roc_auc_score(lab, pr, sample_weight=w):.4f} | top features: ' + ', '.join(f'{cols[i]} {imp[i] / imp.sum():.3f}' for i in top), flush=True)
