"""Adversarial validation: can a classifier tell training-table games from test-table games using the stacker features?
AUC near 0.5 = same distribution; clearly above 0.5 = parsing/KataGo settings differ between the two extractions (or a real
population shift). Prints the most discriminative features so the cause can be found.
Usage: python src/adv_val.py --train data_proc/kata_games8p.pkl --test data_proc/test_feats/test_table.pkl [--drop-hd]"""
import argparse, sys, os
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--train', nargs='+', required=True); ap.add_argument('--test', nargs='+', required=True)
    ap.add_argument('--threads', type=int, default=4); ap.add_argument('--max-per-side', type=int, default=30000); ap.add_argument('--drop', nargs='*', default=['cnn_'], help='feature prefixes to ignore (CNN logits are in-sample for training players)')
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    def load(fs, lab):
        d = pd.concat([pd.read_pickle(f) for f in fs]).drop_duplicates('key')
        if len(d) > a.max_per_side: d = d.iloc[rng.choice(len(d), a.max_per_side, replace=False)]
        d = d.copy(); d['is_test'] = lab; return d
    tr, te = load(a.train, 0), load(a.test, 1)
    feats = [c for c in tr.columns if c in te.columns and c not in ('key', 'label', 'player', 'is_test') and not any(c.startswith(p) for p in a.drop)]
    df = pd.concat([tr, te], ignore_index=True); X = df[feats].values.astype(np.float32); y = df['is_test'].values
    grp = df['player'].values if 'player' in df else np.arange(len(df))
    grp = np.where(grp < 0, -np.arange(len(df)) - 1, grp)  # test rows without a player id: each its own group
    oof = np.zeros(len(df)); imp = np.zeros(len(feats))
    for k, (A, B) in enumerate(GroupKFold(5).split(X, y, grp)):
        bst = lgb.train(dict(objective='binary', learning_rate=0.05, num_leaves=15, min_data_in_leaf=50, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=a.threads, seed=k),
                        lgb.Dataset(X[A], y[A]), 300)
        oof[B] = bst.predict(X[B]); imp += bst.feature_importance('gain')
    auc = roc_auc_score(y, oof)
    print(f'train rows {len(tr)}  test rows {len(te)}  features {len(feats)}  adversarial AUC {auc:.4f}  (0.5 = indistinguishable)')
    order = np.argsort(-imp)[:15]
    print('top discriminative features (gain share, train mean vs test mean):')
    for i in order:
        print(f'  {feats[i]:26s} {imp[i] / imp.sum():.3f}   {tr[feats[i]].mean():+.4f} vs {te[feats[i]].mean():+.4f}')
    if auc > 0.6: print('WARNING: distributions differ; check SGF parsing, handicap handling, komi/rules and KataGo config before trusting the model on the test set.')


if __name__ == '__main__':
    main()
