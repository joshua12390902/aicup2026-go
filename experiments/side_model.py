"""Side-symmetric per-game strength model. The symmetric tables (AICUP_SYM_OPP=1) describe the target side and the opponent side with the
same features; one LightGBM is trained on both views of every game (target view and opponent view renamed to the same columns, a flag
is_opp, colour and signed handicap seen from that side), label = rank of the question's player. The opponent view then profits from twice
the rows and from the target rows' cleaner supervision. Folds, inner split and parameters as src/stack_cv.py.
Writes runs/cv_SIDEo and runs/cv_SIDEt (oof.npz + meta.json like a stacker: evidence channels for experiments/twochan2.py).
  python experiments/side_model.py [--name SIDE] [--tables ...]"""
import sys, os, json, re, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, score_metric
ap = argparse.ArgumentParser(); ap.add_argument('--name', default='SIDE'); ap.add_argument('--tables', nargs='+', default=['data_proc/kata_gamesA_sym.pkl', 'data_proc/kata_gamesB_val_sym.pkl', 'data_proc/kata_gamesB_tr_sym.pkl']); ap.add_argument('--threads', type=int, default=6); ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()
T = pd.concat([pd.read_pickle(t) for t in a.tables]).drop_duplicates('key').reset_index(drop=True); y = T['label'].values.astype(int); player = T['player'].values; fo = pd.read_csv('runs/cv_AB_v5/folds.csv').set_index('player')['fold']; fold = fo.reindex(player).values.astype(int)
PAIR = [('t_', 'o_'), ('topen_', 'oopen_'), ('tmid_', 'omid_'), ('tend_', 'oend_'), ('x_', 'y_'), ('xopen_', 'yopen_'), ('xmid_', 'ymid_'), ('xend_', 'yend_')]
def other(c):
    for tp, op in PAIR:
        if c.startswith(tp): return op + c[len(tp):]
    return None
tcols = [c for c in T.columns if other(c) is not None and other(c) in T.columns]; ocols = [other(c) for c in tcols]; print(len(T), 'games,', len(tcols), 'paired side features', flush=True)
def view(cols, opp):
    X = T[cols].values.astype(np.float32); col = T['color'].values.astype(np.float32); hs = T['hd_signed'].values.astype(np.float32)
    extra = np.column_stack([T['n_moves'].values, T['hd'].values, (1 - col) if opp else col, -hs if opp else hs, np.full(len(T), float(opp))]).astype(np.float32); return np.hstack([X, extra])
XT = view(tcols, 0); XO = view(ocols, 1); X = np.vstack([XT, XO]); Y = np.concatenate([y, y]); PL = np.concatenate([player, player]); FD = np.concatenate([fold, fold]); n = len(T)
oof = np.zeros((2 * n, NUM_CLASSES)); priors = {}; rng = np.random.default_rng(a.seed)
for f in range(5):
    tr = FD != f; te = FD == f; pls = np.unique(PL[tr]); inner = set(rng.choice(pls, int(len(pls) * 0.12), replace=False).tolist()); isin = pd.Series(PL).isin(inner).values; A = tr & ~isin; B = tr & isin
    prior = np.bincount(Y[A], minlength=NUM_CLASSES) / A.sum(); priors[str(f)] = prior.tolist()
    params = dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=0.03, num_leaves=31, min_data_in_leaf=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=a.threads, seed=a.seed)
    dtr = lgb.Dataset(X[A], Y[A]); bst = lgb.train(params, dtr, 5000, valid_sets=[lgb.Dataset(X[B], Y[B], reference=dtr)], callbacks=[lgb.early_stopping(200, verbose=False)]); oof[te] = bst.predict(X[te], num_iteration=bst.best_iteration)
    print(f'fold {f}: {bst.best_iteration} rounds; held-out acc target view {(oof[:n][fold == f].argmax(1) == y[fold == f]).mean():.4f} opponent view {(oof[n:][fold == f].argmax(1) == y[fold == f]).mean():.4f}', flush=True)
for nm, P in (('t', oof[:n]), ('o', oof[n:])):
    out = f'runs/cv_{a.name}{nm}'; os.makedirs(out, exist_ok=True); np.savez(out + '/oof.npz', key=T['key'].values.astype(np.int64), probs=P, label=y, player=player, fold=fold); json.dump({'fold_priors': priors, 'source': 'experiments/side_model.py', 'tables': a.tables}, open(out + '/meta.json', 'w'))
    print(f'{out}: OOF single-game acc {(P.argmax(1) == y).mean():.4f} metric {score_metric(P.argmax(1), y):.4f}', flush=True)
