"""Second-level variants on a cv stacker's out-of-fold per-game probabilities (CPU only):
 * evidence floor (clip per-game log p before aggregating),
 * LR with m*log n, LR with question-level pooled humanSL log-likelihoods (sum over all target moves of the question),
 * a question-level LightGBM on the same features.
Everything is fold-crossed over players (second level trained on questions of the other folds' players).
Usage: python src/agg_q2.py runs/cv_k8r3v_p3f --table data_proc/kata_games8p.pkl data_proc/kata_games3p.pkl data_proc/kata_val8pf.pkl [--seed 0]"""
import argparse, json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(__file__))
from common import decide, NUM_CLASSES
from stack_cv import softmax, lr_features
from agg_compare import scores, macro

from stack_cv import PROF_ALL as PROF, pool_arrays, pooled, mle_x


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cv'); ap.add_argument('--table', nargs='+', required=True); ap.add_argument('--nmin', type=int, default=5); ap.add_argument('--nmax', type=int, default=20)
    ap.add_argument('--min-games', type=int, default=9); ap.add_argument('--per-player', type=int, default=3); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--boot', type=int, default=2000); ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--split', default='data_proc/v11/split.npz')
    a = ap.parse_args()
    z = np.load(os.path.join(a.cv, 'oof.npz')); meta = json.load(open(os.path.join(a.cv, 'meta.json')))
    P, y, player, fold, key = z['probs'], z['label'].astype(int), z['player'], z['fold'], z['key']
    pri = np.array([meta['fold_priors'][str(f)] for f in range(int(fold.max()) + 1)]); lpri = np.log(pri[fold])
    pi_nat = np.asarray(meta['prior_natural_players']); ln = np.log(pi_nat); rng = np.random.default_rng(a.seed)
    T = pd.concat([pd.read_pickle(t) for t in a.table]).drop_duplicates('key').set_index('key').loc[key]
    G = pool_arrays(T)
    vp = set(np.load(a.split)['val_players'].tolist()); isval = np.array([p in vp for p in player])
    by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}
    Q = []
    for p, ii in by.items():
        if len(ii) < a.min_games: continue
        for _ in range(a.per_player):
            n = int(rng.integers(a.nmin, min(a.nmax, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
    qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qv = np.array([isval[i[0]] for _, i in Q])
    print(f'{len(Q)} questions from {len(np.unique(qp))} players ({qv.mean():.2f} of questions from CNN-val players), mean {qn.mean():.1f} games', flush=True)
    # training questions for the second level
    TR = []
    for p, ii in by.items():
        for _ in range(6):
            n = int(rng.integers(1, len(ii) + 1)); TR.append((p, rng.choice(ii, n, replace=False)))
    Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR])
    def evid(floor):
        lp = np.log(np.maximum(P, floor) + 1e-12) if floor else np.log(P + 1e-9); return lp - lpri
    feats = {}
    for floor in (0, 1e-3, 1e-2):
        ev = evid(floor)
        feats[f'lr f{floor}'] = (lambda ev: (lambda ii: lr_features(ev[ii], len(ii))))(ev)
    ev0 = evid(0)
    feats['lr+mlogn'] = lambda ii: np.concatenate([lr_features(ev0[ii], len(ii)), ev0[ii].mean(0) * np.log(len(ii))])
    feats['pool only'] = lambda ii: np.concatenate([pooled(G, ii), [np.log(len(ii))]])
    feats['lr+pool'] = lambda ii: np.concatenate([lr_features(ev0[ii], len(ii)), pooled(G, ii)])
    feats['lr+mlogn+pool'] = lambda ii: np.concatenate([lr_features(ev0[ii], len(ii)), ev0[ii].mean(0) * np.log(len(ii)), pooled(G, ii)])
    S = {}
    for floor in (0, 1e-3, 1e-2):
        ev = evid(floor); Ze = np.stack([ev[i].mean(0) for _, i in Q]); S[f'evidence T=1 +natural f{floor}'] = Ze + ln; S[f'evidence T=0.4 +natural f{floor}'] = Ze / 0.4 + ln
    def fit_lr(name, fn):
        F = np.stack([fn(i) for _, i in TR]); mu, sd = F.mean(0), F.std(0) + 1e-6; QF = np.stack([fn(i) for _, i in Q]); Z = np.zeros((len(Q), NUM_CLASSES))
        for f in range(int(fold.max()) + 1):
            clf = LogisticRegression(C=0.3, max_iter=3000).fit((F[Tf != f] - mu) / sd, Ty[Tf != f]); m = qf == f
            if m.any(): Z[m] = np.log(clf.predict_proba((QF[m] - mu) / sd) + 1e-9)
        return Z
    def fit_gbm(name, fn):
        F = np.stack([fn(i) for _, i in TR]); QF = np.stack([fn(i) for _, i in Q]); Z = np.zeros((len(Q), NUM_CLASSES)); r2 = np.random.default_rng(1)
        for f in range(int(fold.max()) + 1):
            tr = Tf != f; pls = np.unique([p for p, _ in TR])
            # inner split by player for early stopping
            Tp = np.array([p for p, _ in TR]); inner = set(r2.choice(pls, int(0.15 * len(pls)), replace=False).tolist()); isin = np.array([p in inner for p in Tp])
            A = tr & ~isin; B = tr & isin
            params = dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=0.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0, verbose=-1, num_threads=a.threads, seed=0)
            bst = lgb.train(params, lgb.Dataset(F[A], Ty[A]), 2000, valid_sets=[lgb.Dataset(F[B], Ty[B])], callbacks=[lgb.early_stopping(100, verbose=False)])
            m = qf == f
            if m.any(): Z[m] = np.log(bst.predict(QF[m], num_iteration=bst.best_iteration) + 1e-9)
        return Z
    for name, fn in feats.items():
        S[f'LR[{name}] +natural'] = fit_lr(name, fn); print('fitted LR', name, flush=True)
    for name in ('lr f0', 'lr+pool'):
        S[f'GBM[{name}] +natural'] = fit_gbm(name, feats[name]); print('fitted GBM', name, flush=True)
    R = {k: scores(decide(softmax(v)), qy) for k, v in S.items()}
    print(f'\n{"rule":40s} micro  macro  | n5-8  n9-12 n13+ | cnn-train cnn-val players')
    for k, s in R.items():
        b = [s[(qn >= lo) & (qn <= hi)].mean() for lo, hi in ((5, 8), (9, 12), (13, 99))]
        print(f'{k:40s} {s.mean():.4f} {macro(s, qy):.4f} | {b[0]:.3f} {b[1]:.3f} {b[2]:.3f} | {s[~qv].mean():.4f} {s[qv].mean():.4f}')
    ps = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in ps}
    def boot(a_, b_):
        out = []
        for _ in range(a.boot):
            ii = np.concatenate([idx[p] for p in rng.choice(ps, len(ps))]); out.append(R[a_][ii].mean() - R[b_][ii].mean())
        return np.mean(out), np.percentile(out, 2.5), np.percentile(out, 97.5)
    base = 'LR[lr f0] +natural'
    print(f'\npaired bootstrap over players, micro, rule minus {base}:')
    for k in R:
        if k == base: continue
        d, lo, hi = boot(k, base); print(f'  {k:40s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]')
    base2 = 'LR[lr+pool] +natural'  # the rule predict_stack --agg lr_pool implements
    print(f'\npaired bootstrap over players, micro, rule minus {base2}:')
    for k in ('LR[lr+mlogn+pool] +natural', 'GBM[lr+pool] +natural'):
        d, lo, hi = boot(k, base2); print(f'  {k:40s} {d:+.4f} [{lo:+.4f}, {hi:+.4f}]')


if __name__ == '__main__':
    main()
