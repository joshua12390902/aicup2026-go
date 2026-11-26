"""Per-game LightGBM stacker on KataGo features (+ optional CNN per-game logits).
Train on train-player games, evaluate per game and per player-group (all that player's games = one query),
with the official metric. Saves model + feature list to runs/stack_<name>/.
Usage: python src/stack.py --name k1 [--table A.pkl B.pkl] [--cnn a.npz b.npz] [--eval-keys data_proc/kata_games.pkl] [--seeds 3]
  --table      one or more per-game feature tables (concatenated; columns must match)
  --cnn        one or more per-game CNN logit files (looked up by key; every game needs one)
  --eval-keys  restrict the *reported* group metric to val games in this table (e.g. the 4-games-per-player set),
               so numbers stay comparable when more games per player are added
  --seeds      average predictions of N LightGBM models with different seeds (bagging/feature sampling)"""
import argparse, json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from common import score_metric, decide, NUM_CLASSES
ROOT = os.path.join(os.path.dirname(__file__), '..')


def add_cnn(df, L):
    """Attach per-game CNN mean logits L [n,10] (row-aligned with df) as stacker features."""
    L = L - L.mean(1, keepdims=True)
    for i in range(NUM_CLASSES): df[f'cnn_{i}'] = L[:, i]
    p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    df['cnn_exp'] = (p * np.arange(NUM_CLASSES)).sum(1); df['cnn_arg'] = L.argmax(1)
    return df


def add_cnn_side(df, Lt, Lo):
    """Per-side CNN mean logits (rows aligned with df): cnnt_* over the target's moves, cnno_* over the opponent's (centred, plus expected rank), for the one-side evidence channels."""
    for nm, L in (('cnnt', Lt), ('cnno', Lo)):
        L = L - L.mean(1, keepdims=True); p = np.exp(L - L.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        for i in range(NUM_CLASSES): df[f'{nm}_{i}'] = L[:, i]
        df[f'{nm}_exp'] = (p * np.arange(NUM_CLASSES)).sum(1)
    return df


def load_table(cnn_paths, tables):
    if isinstance(tables, str): tables = [tables]
    if isinstance(cnn_paths, str): cnn_paths = [cnn_paths] if cnn_paths else []
    df = pd.concat([pd.read_pickle(t) for t in tables], ignore_index=True)
    if cnn_paths:
        m = {}
        for p in cnn_paths:
            z = np.load(p); L = z['logits']  # one read: indexing z['logits'] per key re-decompresses it, and each view kept the whole array alive (49 GiB on the 55k-game tables)
            m.update({int(k): L[i] for i, k in enumerate(z['key'])})
        add_cnn(df, np.stack([m[int(k)] for k in df['key']]))
    return df


def group_eval(probs, y, groups, name):
    """Average log-probs per group -> decide/argmax -> metric."""
    logp = np.log(probs + 1e-9); out = {}
    gl = pd.DataFrame(logp).groupby(groups).mean(); gy = pd.Series(y).groupby(groups).first().loc[gl.index].values
    z = gl.values; q = np.exp(z - z.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    out[name + '_group_argmax'] = score_metric(q.argmax(1), gy); out[name + '_group_decide'] = score_metric(decide(q), gy)
    out[name + '_game_argmax'] = score_metric(probs.argmax(1), y)
    dc = decide(q); out[name + '_group_decide_macro'] = float(np.mean([score_metric(dc[gy == k], gy[gy == k]) for k in range(NUM_CLASSES) if (gy == k).any()]))
    return out, q, gy


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--cnn', nargs='*', default=[])
    ap.add_argument('--table', nargs='+', default=[os.path.join(ROOT, 'data_proc', 'kata_games.pkl')]); ap.add_argument('--rounds', type=int, default=3000); ap.add_argument('--lr', type=float, default=0.03); ap.add_argument('--leaves', type=int, default=31)
    ap.add_argument('--min-leaf', type=int, default=40); ap.add_argument('--ff', type=float, default=0.7); ap.add_argument('--l2', type=float, default=1.0); ap.add_argument('--seeds', type=int, default=1); ap.add_argument('--eval-keys', default='')
    ap.add_argument('--threads', type=int, default=16); ap.add_argument('--balance', action='store_true', help='class-balanced sample weights (train prior is proportional to players per class, test is probably uniform)')
    a = ap.parse_args()
    df = load_table(a.cnn, a.table); split = np.load(os.path.join(ROOT, 'data_proc', 'split.npz'))
    val_players = set(split['val_players'].tolist())
    is_val = df['player'].isin(val_players).values
    feats = [c for c in df.columns if c not in ('key', 'label', 'player')]
    X = df[feats].values.astype(np.float32); y = df['label'].values.astype(int)
    Xtr, ytr, Xva, yva = X[~is_val], y[~is_val], X[is_val], y[is_val]
    print(f'train games {len(ytr)}  val games {len(yva)}  features {len(feats)}', flush=True)
    pv = np.zeros((len(yva), NUM_CLASSES)); iters = []; bsts = []
    for s in range(a.seeds):
        params = dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_leaf,
                      feature_fraction=a.ff, bagging_fraction=0.8, bagging_freq=1, lambda_l2=a.l2, verbose=-1, num_threads=a.threads, seed=s)
        w = (1.0 / np.bincount(ytr, minlength=NUM_CLASSES)[ytr]) * len(ytr) / NUM_CLASSES if a.balance else None
        dtr = lgb.Dataset(Xtr, ytr, weight=w); dva = lgb.Dataset(Xva, yva, reference=dtr)
        bst = lgb.train(params, dtr, a.rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(500)])
        print('seed', s, 'best iteration', bst.best_iteration, flush=True)
        pv += bst.predict(Xva, num_iteration=bst.best_iteration) / a.seeds; iters.append(bst.best_iteration); bsts.append(bst)
    groups = df['player'].values[is_val]
    res, q, gy = group_eval(pv, yva, groups, 'stack')
    if a.eval_keys:
        sub = df['key'][is_val].isin(set(pd.read_pickle(a.eval_keys)['key'].tolist())).values
        r2, q, gy = group_eval(pv[sub], yva[sub], groups[sub], 'stack_subset'); res.update(r2)
        print(f'subset eval: {sub.sum()} val games, {len(gy)} groups')
    if a.cnn:
        Lc = df[[f'cnn_{i}' for i in range(NUM_CLASSES)]].values[is_val]
        pc = np.exp(Lc - Lc.max(1, keepdims=True)); pc /= pc.sum(1, keepdims=True)
        r2, _, _ = group_eval(pc, yva, groups, 'cnn_only'); res.update(r2)
    for k, v in res.items(): print(f'{k}: {v:.4f}')
    ng = pd.Series(yva).groupby(groups).size(); print('games per val group:', ng.value_counts().sort_index().to_dict())
    imp = pd.Series(np.mean([b.feature_importance('gain') for b in bsts], 0), index=feats).sort_values(ascending=False); print('top features:'); print((imp / imp.sum()).head(15).round(3).to_string())
    out = os.path.join(ROOT, 'runs', f'stack_{a.name}'); os.makedirs(out, exist_ok=True)
    for i, b in enumerate(bsts):
        b.save_model(os.path.join(out, 'model.txt' if i == 0 else f'model_{i}.txt'), num_iteration=b.best_iteration)
    json.dump({'features': feats, 'cnn': a.cnn, 'table': a.table, 'results': res, 'best_iteration': iters, 'seeds': a.seeds, 'params': vars(a),
               'train_prior': (np.bincount(ytr, minlength=NUM_CLASSES) / len(ytr)).round(4).tolist()}, open(os.path.join(out, 'meta.json'), 'w'), indent=1)
    np.savez(os.path.join(out, 'val_group_probs.npz'), probs=q, y=gy)


if __name__ == '__main__':
    main()
