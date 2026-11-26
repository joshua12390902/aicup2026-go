"""Does a shared NN symmetry across profiles (nnRandomize=false) carry more signal? Same games, same trained per-game models (each fold's model on its held-out players),
only the KataGo features change: random-symmetry table vs fixed-symmetry re-extraction. Lower bound, because the models were trained on the noisier features."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from stack_features import build_table
from stack import add_cnn
from common import decide, NUM_CLASSES
from agg_compare import scores
from stack_cv import pool_arrays, pooled, mle_x
cv = sys.argv[1]; F_dir = sys.argv[2]; prof = ['15k','8k','6k','4k','3k','2k','1k','1d','3d','5d','7d']
M = json.load(open(f'{cv}/meta.json')); z = np.load(f'{cv}/oof.npz'); fold_of = dict(zip(z['key'].tolist(), z['fold'].tolist())); oof = dict(zip(z['key'].tolist(), range(len(z['key']))))
new, _ = build_table([F_dir], prof, []); new = new[new['key'].isin(oof)].reset_index(drop=True); print(len(new), 'games')
old = pd.read_pickle('data_proc/kata_gamesAx.pkl').set_index('key').loc[new['key']].reset_index()
logits = {}
for p in M['cnn']:
    c = np.load(p); L = c['logits']; logits.update({int(k): L[i] for i, k in enumerate(c['key'])})
C = np.stack([logits[int(k)] for k in new['key']])
for d in (new, old): add_cnn(d, C)
y = new['label'].values.astype(int); f = np.array([fold_of[int(k)] for k in new['key']]); feats = M['features']; player = new['player'].values
def predict(df):
    P = np.zeros((len(df), NUM_CLASSES)); X = df[feats].values.astype(np.float32)
    for k in range(5):
        m = f == k; P[m] = lgb.Booster(model_file=f'{cv}/model_f{k}_s0.txt').predict(X[m])
    return P
Pn, Po = predict(new), predict(old); Pz = z['probs'][[oof[int(k)] for k in new['key']]]
print('sanity: old table through the same models vs saved OOF, max abs diff', float(np.abs(Po - Pz).max()))
ll = lambda P: -np.log(P[np.arange(len(y)), y] + 1e-9)
print(f'single game: logloss random {ll(Po).mean():.4f} fixed {ll(Pn).mean():.4f}; acc random {(Po.argmax(1)==y).mean():.4f} fixed {(Pn.argmax(1)==y).mean():.4f}')
pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); pp = np.unique(player); idx = {p: np.flatnonzero(player == p) for p in pp}
def q(P, T=0.5):
    ev = np.log(P + 1e-9) - np.log(pri[f]); Z = np.stack([ev[idx[p]].mean(0) / T + np.log(M['prior_natural_players']) for p in pp]); Z -= Z.max(1, keepdims=True); Q = np.exp(Z); return Q / Q.sum(1, keepdims=True)
qy = np.array([y[idx[p][0]] for p in pp]); Sn, So = scores(decide(q(Pn)), qy), scores(decide(q(Po)), qy); print(f'n=4 questions ({len(pp)} players, T=0.5): random {So.mean():.4f} fixed {Sn.mean():.4f}')
r = np.random.default_rng(0); pl = [ll(Pn)[idx[p]].mean() - ll(Po)[idx[p]].mean() for p in pp]; pl = np.array(pl); b = [pl[r.integers(0, len(pl), len(pl))].mean() for _ in range(2000)]; print(f'logloss fixed - random per player {pl.mean():+.4f} [{np.percentile(b,2.5):+.4f}, {np.percentile(b,97.5):+.4f}]')
d = Sn - So; b = [d[r.integers(0, len(d), len(d))].mean() for _ in range(2000)]; print(f'score fixed - random {d.mean():+.4f} [{np.percentile(b,2.5):+.4f}, {np.percentile(b,97.5):+.4f}]')
def pool_score(df):
    G = pool_arrays(df); m = np.array([[mle_x((G['LT'][idx[p]] * G['nt'][idx[p]][:, None]).sum(0) / G['nt'][idx[p]].sum(), G['px'])] for p in pp])[:, 0]; return m
for name, d_ in (('random', old), ('fixed', new)): print(f'pooled humanSL MLE rank vs label at n=4, {name}: corr {np.corrcoef(pool_score(d_), qy)[0, 1]:.4f}')
for c in ('t_lhd_2k_3k', 't_lhd_1d_1k', 't_lhd_last_first', 't_postmean_exp_rank', 'x_mle', 't_best2k'):
    print(f'{c:22s} corr with label random {np.corrcoef(np.nan_to_num(old[c].values.astype(float)), y)[0,1]:+.4f} fixed {np.corrcoef(np.nan_to_num(new[c].values.astype(float)), y)[0,1]:+.4f}')
