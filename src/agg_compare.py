"""Compare question-level aggregation rules on a cv stacker's out-of-fold per-game probabilities, on test-like questions.
Second-level LR is fold-crossed over players; confidence intervals come from a paired bootstrap over PLAYERS (questions of one player are correlated).
Usage: python src/agg_compare.py runs/cv_k8r3v_p3 [--nmin 5 --nmax 20 --min-games 9 --per-player 3]"""
import argparse, json, os, sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, os.path.dirname(__file__))
from common import decide, NUM_CLASSES
from stack_cv import softmax, lr_features


def scores(pred, y):
    d = np.abs(pred - y); return np.where(d == 0, 1.0, np.where(d == 1, np.exp(-1), 0.0))


def macro(s, y):
    return float(np.mean([s[y == k].mean() for k in range(NUM_CLASSES) if (y == k).any()]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cv'); ap.add_argument('--nmin', type=int, default=5); ap.add_argument('--nmax', type=int, default=20); ap.add_argument('--min-games', type=int, default=9, help='questions only from players with at least this many analysed games')
    ap.add_argument('--per-player', type=int, default=3); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--boot', type=int, default=2000)
    a = ap.parse_args()
    z = np.load(os.path.join(a.cv, 'oof.npz')); meta = json.load(open(os.path.join(a.cv, 'meta.json')))
    P, y, player, fold = z['probs'], z['label'].astype(int), z['player'], z['fold']
    logp = np.log(P + 1e-9); pri = np.array([meta['fold_priors'][str(f)] for f in range(int(fold.max()) + 1)]); ev = logp - np.log(pri[fold])
    pi_nat = np.asarray(meta['prior_natural_players']); rng = np.random.default_rng(a.seed)
    by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}
    Q = []
    for p, ii in by.items():
        if len(ii) < a.min_games: continue
        for _ in range(a.per_player):
            n = int(rng.integers(a.nmin, min(a.nmax, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
    qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q])
    print(f'{len(Q)} questions from {len(np.unique(qp))} players, mean {qn.mean():.1f} games (max {qn.max()}); class counts {np.bincount(qy, minlength=NUM_CLASSES).tolist()}')
    # fold-crossed player-level LR: trained on questions of the other folds' players, random sizes up to each player's game count
    F, Ly, Lf = [], [], []
    for p, ii in by.items():
        for _ in range(6):
            n = int(rng.integers(1, len(ii) + 1)); F.append(lr_features(ev[rng.choice(ii, n, replace=False)], n)); Ly.append(y[ii[0]]); Lf.append(fold[ii[0]])
    F, Ly, Lf = np.array(F), np.array(Ly), np.array(Lf); mu, sd = F.mean(0), F.std(0) + 1e-6
    QF = np.stack([lr_features(ev[i], len(i)) for _, i in Q]); ZL = np.zeros((len(Q), NUM_CLASSES))
    for f in range(int(fold.max()) + 1):
        clf = LogisticRegression(C=0.3, max_iter=2000).fit((F[Lf != f] - mu) / sd, Ly[Lf != f]); m = qf == f
        if m.any(): ZL[m] = np.log(clf.predict_proba((QF[m] - mu) / sd) + 1e-9)
    Ze = np.stack([ev[i].mean(0) for _, i in Q]); Zo = np.stack([logp[i].mean(0) for _, i in Q]); ln = np.log(pi_nat)
    S = {'old mean_logp (prior x n)': Zo}
    for T in (1.0, 0.7, 0.4):
        S[f'evidence T={T} +uniform'] = Ze / T; S[f'evidence T={T} +natural'] = Ze / T + ln
    S['LR +uniform'] = ZL - ln; S['LR +natural'] = ZL
    R = {k: scores(decide(softmax(v)), qy) for k, v in S.items()}
    print(f'{"rule":30s} micro  macro  | n5-8  n9-12 n13+  (micro) | predicted-class counts')
    for k, s in R.items():
        b = [s[(qn >= lo) & (qn <= hi)].mean() for lo, hi in ((5, 8), (9, 12), (13, 99))]
        print(f'{k:30s} {s.mean():.4f} {macro(s, qy):.4f} | {b[0]:.3f} {b[1]:.3f} {b[2]:.3f} | {np.bincount(decide(softmax(S[k])), minlength=NUM_CLASSES).tolist()}')
    ps = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in ps}
    def boot(a_, b_, use_macro):
        out = []
        for _ in range(a.boot):
            ii = np.concatenate([idx[p] for p in rng.choice(ps, len(ps))]); out.append(macro(R[a_][ii], qy[ii]) - macro(R[b_][ii], qy[ii]) if use_macro else R[a_][ii].mean() - R[b_][ii].mean())
        return np.mean(out), np.percentile(out, 2.5), np.percentile(out, 97.5)
    print('paired bootstrap over players (first minus second, 95% CI):')
    for x, w, um in (('evidence T=0.4 +uniform', 'evidence T=1.0 +uniform', True), ('LR +uniform', 'evidence T=1.0 +uniform', True), ('LR +uniform', 'evidence T=0.4 +uniform', True), ('evidence T=1.0 +uniform', 'old mean_logp (prior x n)', True),
                     ('evidence T=0.4 +natural', 'old mean_logp (prior x n)', False), ('LR +natural', 'evidence T=0.4 +natural', False)):
        d, lo, hi = boot(x, w, um); print(f'  {"macro" if um else "micro"}: {x} - {w}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]')


if __name__ == '__main__':
    main()
