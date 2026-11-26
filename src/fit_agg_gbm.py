"""Question-level LightGBM second stage (agg_q2's GBM[lr+pool]) for a cv stacker; used by predict_stack --agg gbm_pool.
  python src/fit_agg_gbm.py runs/cv_AB_e18r --table A.pkl B_val.pkl B_tr.pkl [--seeds 3] [--threads 8]
Training questions: same recipe as agg_q2 (6 per player, 1..all of the player's games, out-of-fold per-game probabilities).
The fold-crossed check replays agg_q2's question sampling, so with the same --seed its single-seed score reproduces agg_q2's GBM line
and the 3-seed line shows what the ensemble that is saved actually scores. Saves <cv>/agg_gbm_s<i>.txt, trained on all players."""
import argparse, json, os
import sys
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NUM_CLASSES, decide, score_metric
from stack_cv import pool_arrays, lr_features_pool
from qfeat import arrays, question, chan


def train_one(F, y, players, mask, seed, threads):
    pls = np.unique(players); inner = np.random.default_rng(seed).choice(pls, int(0.15 * len(pls)), replace=False); isin = np.isin(players, inner)
    A = mask & ~isin; B = mask & isin
    params = dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=0.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=2.0, verbose=-1, num_threads=threads, seed=seed)
    return lgb.train(params, lgb.Dataset(F[A], y[A]), 2000, valid_sets=[lgb.Dataset(F[B], y[B])], callbacks=[lgb.early_stopping(100, verbose=False)])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cv'); ap.add_argument('--table', nargs='+', required=True); ap.add_argument('--seeds', type=int, default=5); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--seed-offset', type=int, default=0, help='added to the question-draw seed and every LightGBM seed (review 2026-11-08: the 5 pipelines of a group were fit with identical seeds; 0 reproduces the saved models)')
    ap.add_argument('--threads', type=int, default=8); ap.add_argument('--nmin', type=int, default=5); ap.add_argument('--nmax', type=int, default=20); ap.add_argument('--min-games', type=int, default=9); ap.add_argument('--per-player', type=int, default=3)
    ap.add_argument('--no-check', action='store_true'); ap.add_argument('--nset', default='', help='training question sizes drawn from this list (e.g. 5,10,15,20, clipped to the player\'s games) instead of uniform 1..n')
    ap.add_argument('--chan', default='', help='opponent-channel stacker (stack_cv.py on the opponent-side features, same tables and folds): its pooled evidence is added to the question features')
    ap.add_argument('--extras', action='store_true', help='add the pooled extras of src/qfeat.py (win rate, both sides\' human-SL estimates, lengths, ...)')
    ap.add_argument('--max-hd', type=int, default=-1, help='draw the questions only from games with handicap <= this (1: as the test set, which has no handicap >= 2 game; the absence of such games must not count as evidence). Default: all games')
    ap.add_argument('--same-colour', action='store_true', help='every training question from games of ONE colour (random colour per question), as the test questions; combine with --max-hd 1')
    ap.add_argument('--xch', nargs='*', default=[], help='extra first-level evidence channels (2026-11-15, E29): pseudo-run dirs with oof.npz (same rows and folds) + meta.json (fold_priors), e.g. the opponent-identity channel of experiments/oid_stack.py; their pooled evidence is added like the opponent channel')
    ap.add_argument('--info', action='store_true', help='add the 12 pooled features of src/qfeat.py info() (2026-11-11, E24 / E25: who made the last move; direction of the handicap-1 games)')
    ap.add_argument('--out-prefix', default='agg_gbm', help='file name prefix of the saved question models (<cv>/<prefix>_s<i>.txt); predict_stack.py --agg-prefix picks them'); a = ap.parse_args()
    nset = [int(x) for x in a.nset.split(',')] if a.nset else None
    z = np.load(os.path.join(a.cv, 'oof.npz')); meta = json.load(open(os.path.join(a.cv, 'meta.json')))
    P, y, player, fold, key = z['probs'], z['label'].astype(int), z['player'], z['fold'], z['key']
    pri = np.array([meta['fold_priors'][str(f)] for f in range(int(fold.max()) + 1)]); ev = np.log(P + 1e-9) - np.log(pri[fold])
    T = pd.concat([pd.read_pickle(t) for t in a.table]).drop_duplicates('key').set_index('key').loc[key]; G = pool_arrays(T)
    evo = None; A = arrays(T.reset_index(), P) if (a.chan or a.extras or a.info or a.xch) else None
    if a.chan:
        zc = np.load(os.path.join(a.chan, 'oof.npz')); mc = json.load(open(os.path.join(a.chan, 'meta.json'))); assert (zc['key'] == key).all() and (zc['fold'] == fold).all(), 'the channel stacker must use the same tables and folds'
        evo = np.log(zc['probs'] + 1e-9) - np.log(np.array([mc['fold_priors'][str(f)] for f in range(int(fold.max()) + 1)])[fold])
    by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; rng = np.random.default_rng(a.seed + a.seed_offset); Q = []; TR = []
    if a.max_hd >= 0:  # a player without such a game keeps all games (rare)
        hd = np.nan_to_num(T['hd'].values.astype(float)); by = {p: (ii[hd[ii] <= a.max_hd] if (hd[ii] <= a.max_hd).any() else ii) for p, ii in by.items()}
    for p, ii in by.items():  # same draw order as agg_q2
        if len(ii) < a.min_games: continue
        for _ in range(a.per_player):
            n = int(rng.integers(a.nmin, min(a.nmax, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
    col = T['color'].values.astype(int)
    for p, ii in by.items():
        for _ in range(6):
            if a.same_colour: c = int(rng.integers(0, 2)); jj = ii[col[ii] == c]; jj = jj if len(jj) else ii[col[ii] == 1 - c]; jj = jj if len(jj) else ii
            else: jj = ii
            n = int(rng.integers(1, min(len(jj), 20) + 1)) if nset is None else min(int(rng.choice(nset)), len(jj)); TR.append((p, rng.choice(jj, n, replace=False)))   # <= 20 games, the test range (review 2026-11-07: D1/D2 tables have up to 30/40 games per player)
    EX = []
    for d_ in a.xch:
        zx = np.load(os.path.join(d_, 'oof.npz')); mx = json.load(open(os.path.join(d_, 'meta.json'))); assert (zx['key'] == key).all() and (zx['fold'] == fold).all(), f'{d_}: other rows or folds than {a.cv}'
        EX.append(np.log(zx['probs'] + 1e-9) - np.log(np.array([mx['fold_priors'][str(f)] for f in range(int(fold.max()) + 1)])[fold]))
    fn = (lambda ii: np.concatenate([question(ev, G, ii, evo, A, a.extras, a.info)] + [chan(E_, A['HD'], ii) for E_ in EX])) if EX else (lambda ii: question(ev, G, ii, evo, A, a.extras, a.info))
    F = np.stack([fn(i) for _, i in TR]); Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR])
    print(f'{len(TR)} training questions, {F.shape[1]} features, max games in a training question {max(len(i) for _, i in TR)}', flush=True)
    if not a.no_check:
        QF = np.stack([fn(i) for _, i in Q]); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); PP = np.zeros((a.seeds, len(Q), NUM_CLASSES))
        for f in range(int(fold.max()) + 1):
            m = qf == f
            for s in range(a.seeds): PP[s, m] = train_one(F, Ty, Tp, Tf != f, s + 1 + a.seed_offset, a.threads).predict(QF[m])
            print(f'check fold {f} done', flush=True)
        for s in range(a.seeds): print(f'fold-crossed {len(Q)} questions, seed {s + 1}: micro {score_metric(decide(PP[s]), qy):.4f}')
        print(f'fold-crossed {a.seeds}-seed ensemble: micro {score_metric(decide(PP.mean(0)), qy):.4f}', flush=True)
    json.dump({'version': 2 if (a.chan or a.extras) else 1, 'chan': a.chan, 'extras': bool(a.extras), 'nfeat': int(F.shape[1]), 'nset': a.nset, 'max_hd': a.max_hd, 'same_colour': a.same_colour, 'info': bool(a.info), 'xch': list(a.xch)}, open(os.path.join(a.cv, f'{a.out_prefix}_meta.json'), 'w'))
    for s in range(a.seeds):
        b = train_one(F, Ty, Tp, np.ones(len(F), bool), s + 1 + a.seed_offset, a.threads); b.save_model(os.path.join(a.cv, f'{a.out_prefix}_s{s}.txt'), num_iteration=b.best_iteration); print(f'saved seed {s}: {b.best_iteration} rounds', flush=True)


if __name__ == '__main__':
    main()
