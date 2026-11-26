"""Is the test set class-balanced (the design is 400 questions per file, exactly 100 per question size; 10 classes -> maybe 10 per class per
size)? Label-free evidence and the value of exploiting it.
(1) Forward test: expected histogram of our predicted classes on the test under H_balanced and under H_training (confusion matrices from
    the simulated questions), against the observed histogram; multinomial log-likelihood ratio.
(2) Value: simulated balanced test sets, decoded with (a) natural prior, (b) uniform prior, (c) balanced assignment (exactly k per class,
    Hungarian on the expected metric), (d) soft balancing (class weights iterated until the mean posterior is uniform). Also what (c)/(d)
    cost if the test follows the training distribution after all.
  python experiments/balance_check.py"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from common import decide, score_metric
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']; z0 = np.load('runs/cv_ABa0_v5/oof.npz'); y, player = z0['label'].astype(int), z0['player']
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; SIM = []
for seed in (0, 1):
    rng = np.random.default_rng(seed); qy = []; qn = []
    for p, ii in by.items():
        if len(ii) < 9: continue
        for _ in range(3):
            n = int(rng.integers(5, min(20, len(ii)) + 1)); i = rng.choice(ii, n, replace=False); qy.append(y[i[0]]); qn.append(n)
    SIM.append((np.mean([np.load(f'data_proc/exp/qprob/a{k}_q{seed}.npy') for k in range(5)], 0), np.array(qy), np.array(qn)))
R = np.concatenate([s[0] for s in SIM]); qy = np.concatenate([s[1] for s in SIM]); qn = np.concatenate([s[2] for s in SIM]); pri = np.asarray(json.load(open('runs/cv_AB_v5/meta.json'))['prior_natural_players'])
U = R / pri; U /= U.sum(1, keepdims=True)  # uniform-prior posteriors
Z = [np.load(f'submission_{n}_probs.npz', allow_pickle=False) for n in ('rank', 'fixed', 'nsetR', 'nsetF')]; qid = Z[0]['qid']; Q = np.mean([z['probs'] for z in Z], 0); QU = Q / pri; QU /= QU.sum(1, keepdims=True)
pub = np.array([str(q).startswith('pub') for q in qid]); T = pd.concat([pd.read_csv(f'tests/rank_prediction_test_{k}.csv', usecols=['question_id', 'num_games']) for k in ('public', 'private')]).set_index('question_id').loc[qid]['num_games'].values
def conf(P):
    C = np.zeros((10, 10)); d = decide(P)
    for j in range(10): C[:, j] = np.bincount(d[qy == j], minlength=10) / (qy == j).sum()
    return C
print('(1) predicted-class histogram on the 800 test questions against two hypotheses about the test labels')
for name, P, PT in (('natural-prior decisions', R, Q), ('uniform-prior decisions', U, QU)):
    C = conf(P); obs = np.bincount(decide(PT), minlength=10); eb = C @ np.full(10, .1); et = C @ pri; ll = lambda e: float((obs * np.log(e / e.sum())).sum())
    print(f'  {name}:'); print('    classes            ', ' '.join(f'{c:>5s}' for c in L)); print('    observed           ', ' '.join(f'{x:5d}' for x in obs)); print('    expected, balanced ', ' '.join(f'{x:5.0f}' for x in eb * 800)); print('    expected, training ', ' '.join(f'{x:5.0f}' for x in et * 800))
    print(f'    chi2 vs balanced {(((obs - eb * 800) ** 2) / (eb * 800)).sum():.1f}, vs training {(((obs - et * 800) ** 2) / (et * 800)).sum():.1f} (9 df; 95% point 16.9);  log-likelihood ratio balanced/training {ll(eb) - ll(et):+.1f}')
def gain(P):  # expected metric of answering each class
    Gm = P.copy(); Gm[:, 1:] += np.exp(-1) * P[:, :-1]; Gm[:, :-1] += np.exp(-1) * P[:, 1:]; return Gm
def assign(P, k):
    Gm = gain(P); r, c = linear_sum_assignment(-np.repeat(Gm, k, axis=1)); out = np.zeros(len(P), int); out[r] = c // k; return out
def soft(P, target, it=200):
    w = np.ones(10)
    for _ in range(it):
        A = P * w; A /= A.sum(1, keepdims=True); w *= target / np.maximum(A.mean(0), 1e-9)
    A = P * w; return A / A.sum(1, keepdims=True)
print('\n(2) value on simulated test sets (mean over 300 draws; sd of the paired difference to a)')
idx = [np.flatnonzero(qy == j) for j in range(10)]; rng = np.random.default_rng(0)
for label, k, mode in (('balanced, 400 questions (40 per class)', 40, 'bal'), ('balanced, 100 questions (10 per class)', 10, 'bal'), ('training-like, 400 questions', 40, 'nat')):
    out = []
    for _ in range(300):
        i = np.concatenate([rng.choice(idx[j], k, replace=False) for j in range(10)]) if mode == 'bal' else rng.choice(len(qy), 10 * k, replace=False)
        yy = qy[i]; out.append((score_metric(decide(R[i]), yy), score_metric(decide(U[i]), yy), score_metric(assign(U[i], k), yy), score_metric(decide(soft(U[i], np.full(10, .1))), yy), score_metric(assign(soft(U[i], np.full(10, .1)), k), yy)))
    o = np.array(out); d = o - o[:, :1]
    print(f'  {label}: (a) natural {o[:, 0].mean():.4f} | (b) uniform {o[:, 1].mean():.4f} ({d[:, 1].mean():+.4f}) | (c) exact balanced assignment {o[:, 2].mean():.4f} ({d[:, 2].mean():+.4f} sd {d[:, 2].std():.4f}) | (d) soft balancing {o[:, 3].mean():.4f} ({d[:, 3].mean():+.4f} sd {d[:, 3].std():.4f}) | (d)+(c) {o[:, 4].mean():.4f} ({d[:, 4].mean():+.4f})')
print('\n(3) observed test predictions by file and question size (natural-prior decisions); a balanced design would give about 10 per class in each row')
for f, m in (('public', pub), ('private', ~pub)):
    for n in (5, 10, 15, 20): print(f'  {f:8s} {n:2d} games:', ' '.join(f'{x:3d}' for x in np.bincount(decide(Q[m & (T == n)]), minlength=10)), '  uniform-prior:', ' '.join(f'{x:3d}' for x in np.bincount(decide(QU[m & (T == n)]), minlength=10)))
