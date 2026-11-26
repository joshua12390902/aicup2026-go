"""Do the question models (trained on mixed-colour questions, as production) read same-colour questions with a bias? The test questions are
all one colour, and on the test set white questions are answered 0.7 ranks higher than black ones although colour and rank are unrelated
among the training players. Fold-crossed question GBM (sizes 5/10/15/20, production settings, 2 seeds) on the C3 pipeline; evaluation
questions per held-out player: mixed colours, black only, white only (same size, handicap <= 1 games), paired within the player.
  python experiments/color_bias.py [k=0] [TAG=C3] [train=mixed|same]      train=same: training questions of one colour, like the test"""
import sys, json, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb, warnings
warnings.filterwarnings('ignore')
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays
from qfeat import arrays, question
from agg_compare import scores
K = int(sys.argv[1]) if len(sys.argv) > 1 else 0; TAG = sys.argv[2] if len(sys.argv) > 2 else 'C3'; TRAIN = sys.argv[3] if len(sys.argv) > 3 else 'mixed'; t0 = time.time()
tabs = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl'] + [f'data_proc/kata_games{t}.pkl' for t in {'C3': ('C1', 'C2', 'C3'), 'D1': ('C1', 'C2', 'C3', 'D1'), 'D2': ('C1', 'C2', 'C3', 'D1', 'D2')}[TAG]]; cv, ch = f'runs/cv_AB{TAG}d{K}_v5', f'runs/cv_AB{TAG}o{K}'
def ev_of(c):
    z = np.load(c + '/oof.npz'); M = json.load(open(c + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); return z, np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']])
z, ev = ev_of(cv); zc, evo = ev_of(ch); key = z['key'].astype(int); y, player, fold = z['label'].astype(int), z['player'], z['fold']
T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T); A = arrays(T, z['probs']); col = T['color'].values.astype(int); ok = A['HD'] < 2
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; pls = np.array(sorted(by)); py = {p: int(y[by[p][0]]) for p in pls}; pf = {p: int(fold[by[p][0]]) for p in pls}
f = lambda ii: question(ev, G, ii, evo, A, True); r = np.random.default_rng(1000); TR = []
for p, ii in by.items():
    for _ in range(6):
        if TRAIN == 'same':   # one colour per question; handicap <= 1 games; size capped by what that colour has
            c = int(r.integers(0, 2)); jj = ii[(col[ii] == c) & ok[ii]]; jj = jj if len(jj) else ii
        else: jj = ii
        TR.append((p, r.choice(jj, min(int(r.choice([5, 10, 15, 20])), len(jj)), replace=False)))
F = np.stack([f(i) for _, i in TR]); Ty = np.array([py[p] for p, _ in TR]); Tp = np.array([p for p, _ in TR]); Tf = np.array([pf[p] for p, _ in TR])
print(f'{cv}: {len(key)} games, {len(pls)} players, {len(TR)} {TRAIN}-colour training questions, mean size {np.mean([len(i) for _, i in TR]):.1f}  ({time.time() - t0:.0f}s)', flush=True)
rq = np.random.default_rng(0); EQ = {}
for n in (5, 10):
    Q = []
    for p in pls:
        ii = by[p][ok[by[p]]]; b = ii[col[ii] == 0]; w = ii[col[ii] == 1]
        if len(b) >= n and len(w) >= n: Q.append((p, rq.choice(ii, n, replace=False), rq.choice(b, n, replace=False), rq.choice(w, n, replace=False)))
    EQ[n] = Q
models = {}
for fd in range(5):
    models[fd] = []
    for s in range(2):
        inner = np.random.default_rng(100 * fd + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != fd) & ~isin; b = (Tf != fd) & isin
        models[fd].append(lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[a], Ty[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]))
print(f'models fitted ({time.time() - t0:.0f}s)', flush=True)
for n, Q in EQ.items():
    qy = np.array([py[p] for p, *_ in Q]); qf = np.array([pf[p] for p, *_ in Q]); out = {}
    for j, name in ((1, 'mixed'), (2, 'colour 0'), (3, 'colour 1')):
        X = np.stack([f(q[j]) for q in Q]); P = np.zeros((len(Q), NUM_CLASSES))
        for fd in range(5): m = qf == fd; P[m] = np.mean([b.predict(X[m]) for b in models[fd]], 0)
        out[name] = P
    er = {k: v @ np.arange(10) for k, v in out.items()}; d = er['colour 1'] - er['colour 0']; s0, s1 = scores(decide(out['colour 0']), qy), scores(decide(out['colour 1']), qy)
    print(f'n={n}: {len(Q)} players (>= {n} games of each colour). true mean rank {qy.mean():.3f} | expected rank: mixed {er["mixed"].mean():.3f}, colour 0 {er["colour 0"].mean():.3f}, colour 1 {er["colour 1"].mean():.3f}; within player colour 1 - colour 0 = {d.mean():+.3f} +- {d.std() / np.sqrt(len(d)):.3f} (sd {d.std():.2f})')
    print(f'      score: mixed {scores(decide(out["mixed"]), qy).mean():.4f}, colour 0 {s0.mean():.4f}, colour 1 {s1.mean():.4f}; logloss mixed {-np.log(out["mixed"][np.arange(len(qy)), qy] + 1e-9).mean():.4f}, colour 0 {-np.log(out["colour 0"][np.arange(len(qy)), qy] + 1e-9).mean():.4f}, colour 1 {-np.log(out["colour 1"][np.arange(len(qy)), qy] + 1e-9).mean():.4f}')
    print('      expected rank - true rank by true class, colour 0 / colour 1: ' + ' '.join(f'{k}:{(er["colour 0"] - qy)[qy == k].mean():+.2f}/{(er["colour 1"] - qy)[qy == k].mean():+.2f}' for k in range(10)), flush=True)
    np.savez(f'data_proc/exp/color_bias_{TAG}{K}_{TRAIN}_n{n}.npz', qy=qy, qp=np.array([q[0] for q in Q]), **{k.replace(' ', ''): v for k, v in out.items()})
