"""Honest cross-validated stacker: 5-fold StratifiedGroupKFold over ALL players (train + val) -> out-of-fold per-game
probabilities, fold models for test time, prior-once aggregation with a temperature per question size, and an optional
player-level logistic regression on top of the OOF evidence.
Usage: python src/stack_cv.py --name cv1 --table data_proc/kata_games8f.pkl data_proc/kata_games3f.pkl --cnn a.npz b.npz [--seeds 2]
Outputs runs/cv_<name>/: model_f{k}_s{s}.txt, oof.npz, folds.csv, meta.json (features, fold priors, T(n) table, LR weights)."""
import argparse, json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(__file__))
from common import score_metric, decide, NUM_CLASSES
from stack import load_table
ROOT = os.path.join(os.path.dirname(__file__), '..')


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def macro(pred, y):
    return float(np.mean([score_metric(pred[y == k], y[y == k]) for k in range(NUM_CLASSES) if (y == k).any()]))


def make_questions(player, label, ns, rng, per_player=1):
    """For each player: random order of their games; question of size n = first n games (only if the player has >= n)."""
    Q = {n: [] for n in ns}; L = {n: [] for n in ns}
    for p, ii in pd.Series(np.arange(len(player))).groupby(player):
        ii = ii.values.copy()
        for _ in range(per_player):
            rng.shuffle(ii)
            for n in ns:
                if len(ii) >= n: Q[n].append(ii[:n].copy()); L[n].append(label[ii[0]])
    return Q, {n: np.asarray(v) for n, v in L.items()}


def lr_features(E, n):
    """E: evidence rows [n,10] of one question -> player-level features."""
    m = E.mean(0); s = E.std(0) if len(E) > 1 else np.zeros(NUM_CLASSES)
    return np.concatenate([m, m * len(E), s, [np.log(len(E))]])


# ---- question-level pooled humanSL features (sum of per-move log-likelihoods over ALL target moves of the question,
# i.e. per-game means weighted by move count), fed to the second-level LR next to the per-game evidence.
PROF_ALL = ['15k', '8k', '6k', '4k', '3k', '2k', '1k', '1d', '3d', '5d', '7d']
PX_ALL = {'15k': -14, '8k': -7, '6k': -5, '4k': -3, '3k': -2, '2k': -1, '1k': 0, '1d': 1, '3d': 3, '5d': 5, '7d': 7}  # continuous rank axis, 1k = 0, 1d = 1


def pool_arrays(df):
    """Per-game arrays needed by pooled(); None if the feature table lacks the columns (old 3-profile tables)."""
    prof = [p for p in PROF_ALL if f't_lh{p}_mean' in df and f'o_lh{p}_mean' in df]
    need = ['n_moves', 't_ll_mean', 't_ll_big', 'hd_signed', 'hd']
    if len(prof) < 3 or any(c not in df for c in need): return None
    f = lambda c: np.nan_to_num(df[c].values.astype(float))
    return {'prof': prof, 'px': np.array([PX_ALL[p] for p in prof], float), 'nt': np.maximum(f('n_moves') / 2.0, 1.0),
            'LT': np.nan_to_num(df[[f't_lh{p}_mean' for p in prof]].values.astype(float)), 'LO': np.nan_to_num(df[[f'o_lh{p}_mean' for p in prof]].values.astype(float)),
            'LL': f('t_ll_mean'), 'BIG': f('t_ll_big'), 'hds': f('hd_signed'), 'hd': f('hd')}


def mle_x(l, px):
    """Quadratic interpolation of the peak of log-likelihood curve l over the profile axis px."""
    i = int(np.argmax(l))
    if i == 0 or i == len(l) - 1: return float(px[i])
    x0, x1, x2 = px[i - 1:i + 2]; y0, y1, y2 = l[i - 1:i + 2]
    d = (x0 - x1) * (y1 - y2) - (x1 - x2) * (y0 - y1)
    if abs(d) < 1e-12: return float(px[i])
    return float(np.clip(0.5 * ((x0 ** 2 - x1 ** 2) * (y1 - y2) - (x1 ** 2 - x2 ** 2) * (y0 - y1)) / d, x0, x2))


def pooled(G, ii):
    """Question-level statistics from the per-game rows ii: move-weighted mean log-likelihood per profile (target and opponent,
    centred at their max), interpolated MLE rank of both sides, pooled score-loss mean and big-loss rate, handicap summary, log total moves."""
    w = G['nt'][ii]; W = w.sum()
    lt = (G['LT'][ii] * w[:, None]).sum(0) / W; lo = (G['LO'][ii] * w[:, None]).sum(0) / W
    return np.concatenate([lt - lt.max(), lo - lo.max(), [mle_x(lt, G['px']), mle_x(lo, G['px']), (G['LL'][ii] * w).sum() / W, (G['BIG'][ii] * w).sum() / W,
                           G['hds'][ii].mean(), (G['hd'][ii] >= 2).mean(), (G['hd'][ii] == 1).mean(), np.log(W)]])


def lr_features_pool(E, G, ii):
    return np.concatenate([lr_features(E, len(ii)), pooled(G, ii)])


def fit_lrs(df, ev, y, player, fold_of, folds, G, rng_seed=2):
    """Second-level LRs on simulated questions (6 per player, random sizes), fold-crossed over players for the printed OOF numbers,
    then refitted on everything. Returns {'lr': ..., 'lr_pool': ... or None}."""
    rngq = np.random.default_rng(rng_seed); F, FP, Ly, Lp, Ln = [], [], [], [], []
    for p, ii in pd.Series(np.arange(len(df))).groupby(player):
        ii = ii.values
        for _ in range(6):
            n = int(rngq.integers(1, len(ii) + 1)); sel = rngq.choice(ii, n, replace=False)
            F.append(lr_features(ev[sel], n)); Ly.append(y[ii[0]]); Lp.append(int(p)); Ln.append(n)
            if G is not None: FP.append(lr_features_pool(ev[sel], G, sel))
    Ly = np.array(Ly); Lp = np.array(Lp); Ln = np.array(Ln); Lf = np.array([fold_of[p] for p in Lp]); out = {}
    for name, X in (('lr', np.array(F)), ('lr_pool', np.array(FP) if G is not None else None)):
        if X is None: out[name] = None; continue
        mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = (X - mu) / sd; pred = np.zeros((len(X), NUM_CLASSES))
        for f in range(folds):
            clf = LogisticRegression(C=0.3, max_iter=3000).fit(Xs[Lf != f], Ly[Lf != f]); pred[Lf == f] = clf.predict_proba(Xs[Lf == f])
        print(f'second-level {name} (OOF over players), decide score by n:', '  '.join(
            f'n{lo}-{hi} {score_metric(decide(pred[(Ln >= lo) & (Ln <= hi)]), Ly[(Ln >= lo) & (Ln <= hi)]):.4f}' for lo, hi in ((1, 1), (2, 3), (4, 5), (6, 8), (9, 20)) if ((Ln >= lo) & (Ln <= hi)).sum() >= 50), flush=True)
        clf = LogisticRegression(C=0.3, max_iter=3000).fit(Xs, Ly)
        out[name] = {'coef': clf.coef_.tolist(), 'intercept': clf.intercept_.tolist(), 'mu': mu.tolist(), 'sd': sd.tolist()}
        if name == 'lr_pool': out[name]['prof'] = G['prof']
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--table', nargs='+', required=True); ap.add_argument('--cnn', nargs='*', default=[])
    ap.add_argument('--fold-seed', type=int, default=0, help='random_state of the player folds (default 0 = the folds every production pipeline uses; research E03 tries a different one per pipeline)'); ap.add_argument('--folds', type=int, default=5); ap.add_argument('--seeds', type=int, default=1); ap.add_argument('--seed-start', type=int, default=0, help='first LightGBM seed, also seeds the inner split (the folds stay the same)'); ap.add_argument('--inner-frac', type=float, default=0.12)
    ap.add_argument('--lr', type=float, default=0.03); ap.add_argument('--leaves', type=int, default=31); ap.add_argument('--min-leaf', type=int, default=40); ap.add_argument('--ff', type=float, default=0.7); ap.add_argument('--l2', type=float, default=1.0)
    ap.add_argument('--threads', type=int, default=8); ap.add_argument('--balance', action='store_true'); ap.add_argument('--per-player', type=int, default=2)
    ap.add_argument('--refit-lr', action='store_true', help='only refit the second-level LRs from the saved oof.npz and update meta.json')
    ap.add_argument('--player-weight', type=float, default=0.0, help='per-game weight = games_of_player ** -this (0.5 = 1/sqrt n); 0 = off')
    ap.add_argument('--feat-keep', default='', help='regex: keep only matching feature columns (ablations)'); ap.add_argument('--feat-drop', default='', help='regex: drop matching feature columns (ablations)')
    ap.add_argument('--train-frac', type=float, default=1.0, help='learning curve over PLAYERS: every fold is trained on this fraction of the players only (nested subsets: the first players of rng(777).permutation(sorted ids), as PFRAC of experiments/qset_big.py); the OOF predictions still cover every player')
    a = ap.parse_args()
    out = os.path.join(ROOT, 'runs', f'cv_{a.name}'); os.makedirs(out, exist_ok=True)
    df = load_table(a.cnn, a.table).reset_index(drop=True)
    feats = [c for c in df.columns if c not in ('key', 'label', 'player')]
    import re
    if a.feat_keep: feats = [c for c in feats if re.search(a.feat_keep, c)]
    if a.feat_drop: feats = [c for c in feats if not re.search(a.feat_drop, c)]
    X = df[feats].values.astype(np.float32); y = df['label'].values.astype(int); player = df['player'].values
    pl = pd.Series(y).groupby(player).first()
    sgk = StratifiedGroupKFold(a.folds, shuffle=True, random_state=a.fold_seed)
    fold_of = {}
    for f, (_, te) in enumerate(sgk.split(np.zeros(len(pl)), pl.values, pl.index.values)):
        for p in pl.index.values[te]: fold_of[int(p)] = f
    fold = np.array([fold_of[int(p)] for p in player])
    pd.DataFrame({'player': pl.index.values, 'fold': [fold_of[int(p)] for p in pl.index.values]}).to_csv(os.path.join(out, 'folds.csv'), index=False)
    print(f'{len(df)} games, {len(pl)} players, {len(feats)} features, folds {np.bincount(fold).tolist()}', flush=True)
    G = pool_arrays(df)
    if a.refit_lr:
        meta = json.load(open(os.path.join(out, 'meta.json'))); z = np.load(os.path.join(out, 'oof.npz'))
        assert np.array_equal(z['key'], df['key'].values.astype(np.int64)), 'table/cnn arguments must match the saved run'
        ev = np.log(z['probs'] + 1e-9) - np.log(np.array([meta['fold_priors'][str(f)] for f in z['fold']]))
        meta.update(fit_lrs(df, ev, y, player, fold_of, a.folds, G)); json.dump(meta, open(os.path.join(out, 'meta.json'), 'w'), indent=1); print('meta.json updated (lr, lr_pool)'); return
    oof = np.zeros((len(df), NUM_CLASSES)); priors = {}; iters = []
    rng = np.random.default_rng(a.seed_start)
    for f in range(a.folds):
        tr = fold != f; te = fold == f
        if a.train_frac < 1: up = np.unique(player); tr = tr & np.isin(player, np.random.default_rng(777).permutation(up)[:int(a.train_frac * len(up))])
        pls = np.unique(player[tr]); inner = set(rng.choice(pls, int(len(pls) * a.inner_frac), replace=False).tolist())
        isin = pd.Series(player).isin(inner).values; A = tr & ~isin; B = tr & isin
        prior = np.bincount(y[A], minlength=NUM_CLASSES) / A.sum(); priors[f] = prior.tolist()
        w = (1.0 / prior[y[A]]) / NUM_CLASSES if a.balance else None
        if a.player_weight:
            cnt = pd.Series(player).map(pd.Series(player).value_counts()).values.astype(float); pw = cnt[A] ** -a.player_weight; pw *= len(pw) / pw.sum()
            w = pw if w is None else w * pw
        for s in range(a.seeds):
            params = dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=a.lr, num_leaves=a.leaves, min_data_in_leaf=a.min_leaf, feature_fraction=a.ff,
                          bagging_fraction=0.8, bagging_freq=1, lambda_l2=a.l2, verbose=-1, num_threads=a.threads, seed=s + a.seed_start)
            dtr = lgb.Dataset(X[A], y[A], weight=w); dva = lgb.Dataset(X[B], y[B], reference=dtr)
            bst = lgb.train(params, dtr, 5000, valid_sets=[dva], callbacks=[lgb.early_stopping(200, verbose=False)])
            bst.save_model(os.path.join(out, f'model_f{f}_s{s}.txt'), num_iteration=bst.best_iteration); iters.append(bst.best_iteration)
            oof[te] += bst.predict(X[te], num_iteration=bst.best_iteration) / a.seeds
        print(f'fold {f}: train {A.sum()} inner {B.sum()} test {te.sum()} iters {iters[-a.seeds:]}  oof game acc so far {(oof[te].argmax(1) == y[te]).mean():.4f}', flush=True)
    np.savez(os.path.join(out, 'oof.npz'), key=df['key'].values.astype(np.int64), probs=oof, label=y, player=player, fold=fold)
    logp = np.log(oof + 1e-9); prior_f = np.array([priors[f] for f in fold]); ev = logp - np.log(prior_f)  # evidence with the fold's train prior removed
    print(f'OOF single-game acc {(oof.argmax(1) == y).mean():.4f} metric {score_metric(oof.argmax(1), y):.4f}')
    # ---- questions of n games; compare aggregation / prior handling; fit T(n)
    pi_nat = np.bincount(pl.values, minlength=NUM_CLASSES) / len(pl)  # label distribution over players (one question per player)
    ns = [1, 2, 4, 6, 8, 10, 12, 16, 20]
    Q, L = make_questions(player, y, ns, np.random.default_rng(1), a.per_player)
    T_tab = {}
    print('n   #q   | prior x n (current) | prior once, natural | uniform (macro) | best T(n) natural: T score')
    for n in ns:
        if len(Q[n]) < 50: continue
        yy = L[n]
        Zc = np.stack([logp[i].mean(0) for i in Q[n]]); Ze = np.stack([ev[i].mean(0) for i in Q[n]])
        cur = score_metric(decide(softmax(Zc)), yy); once = score_metric(decide(softmax(Ze + np.log(pi_nat))), yy); uni = macro(decide(softmax(Ze)), yy); uni_mi = score_metric(decide(softmax(Ze)), yy)
        best = (-1, 1.0)
        for t in np.linspace(0.4, 3.0, 27):
            sc = score_metric(decide(softmax(Ze / t + np.log(pi_nat))), yy)
            if sc > best[0]: best = (sc, float(t))
        T_tab[n] = best[1]
        print(f'{n:<3d} {len(yy):<5d}| {cur:.4f}              | {once:.4f}              | {uni:.4f} (micro {uni_mi:.4f}) | T={best[1]:.1f} {best[0]:.4f}')
    lrs = fit_lrs(df, ev, y, player, fold_of, a.folds, G)
    json.dump({'features': feats, 'cnn': a.cnn, 'table': a.table, 'folds': a.folds, 'seeds': a.seeds, 'fold_priors': priors, 'prior_natural_players': pi_nat.tolist(),
               'T_by_n': T_tab, 'iters': iters, 'lr': lrs['lr'], 'lr_pool': lrs['lr_pool'], 'params': vars(a)},
              open(os.path.join(out, 'meta.json'), 'w'), indent=1)
    print('saved', out)


if __name__ == '__main__':
    main()
