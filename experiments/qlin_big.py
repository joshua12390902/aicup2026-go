"""Linear question family for the big evaluation (research/reports/圍棋段位預測架構調查.md, direction #32; PLAN 2026-11-08): the same
15,648 evaluation questions and the same simulated training questions as experiments/qset_big.py (same seeds), the same version-2
question features (evidence of both stackers + pooled humanSL curves + extras), but the learner is an L2 multinomial logistic
regression on standardised features (C chosen on the inner 15% player split of each fold, as the GBM's early stopping) instead of
LightGBM. Two variants as the GBM: training sizes 1-n (lin) and 5/10/15/20 (linN). Caches lin_/linN_<CT>k<K>_q<seed><SUF>.npy.
Then the PRE-REGISTERED blends (weights fixed before looking): production  GBM 0.5 + set 0.5  vs  GBM 0.4 + set 0.4 + lin 0.2, with the
set family = qset/qsetN (and, if the mt0 caches exist, the mean of qset/qsetN and the mt0 pair); paired bootstrap by player.
Thresholds (roadmap): >= +0.003 with CI excluding 0 -> adopt; +0.001..+0.003 with logloss established -> mix-in candidate; else close.
  python experiments/qlin_big.py SEED K MODE TAG [REF]          (CPU only)"""
import sys, json, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays
from qfeat import arrays, question
from agg_compare import scores, macro
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
seed = int(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 0; MODE = sys.argv[3] if len(sys.argv) > 3 else ''; MODE = '' if MODE == '-' else MODE; TAG = sys.argv[4] if len(sys.argv) > 4 else 'C3'; CT = ('' if TAG == 'C3' else TAG) + os.environ.get('QLOSS', ''); REF = sys.argv[5] if len(sys.argv) > 5 else 'C3'; SUF = MODE + ('' if REF == 'C3' else 'R' + REF); OUT = 'data_proc/exp/qbig'; t0 = time.time()
tabs = ['data_proc/kata_gamesF.pkl', 'data_proc/kata_gamesFC.pkl'] if TAG == 'FC3' else ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl'] + [f'data_proc/kata_games{t}.pkl' for t in {'C3': ('C1', 'C2', 'C3'), 'D1': ('C1', 'C2', 'C3', 'D1'), 'D2': ('C1', 'C2', 'C3', 'D1', 'D2')}[TAG[-2:]]]; cv, ch = f'runs/cv_AB{TAG}d{K}_v5', f'runs/cv_AB{TAG}o{K}'
def ev_of(c):
    z = np.load(c + '/oof.npz'); M = json.load(open(c + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); return z, np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']])
z, ev = ev_of(cv); zc, evo = ev_of(ch); key = z['key'].astype(int); assert (zc['key'] == z['key']).all(); y, player, fold = z['label'].astype(int), z['player'], z['fold']
T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T); A = arrays(T, z['probs'])
by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; pls = np.array(sorted(by)); py = {p: int(y[by[p][0]]) for p in pls}; pf = {p: int(fold[by[p][0]]) for p in pls}
zr = np.load(f'runs/cv_AB{REF}d{K}_v5/oof.npz'); pos = {int(k): i for i, k in enumerate(key)}; rowR = np.array([pos[int(k)] for k in zr['key']]); byR = {int(p): rowR[g.values] for p, g in pd.Series(np.arange(len(rowR))).groupby(zr['player'])}
assert TAG != REF or (rowR == np.arange(len(key))).all(); col = T['color'].values.astype(int)
HD1 = A['HD'] < 2; byE = {p: (ii[HD1[ii]] if 'e' in MODE else ii) for p, ii in byR.items()}; byT = {p: (ii[HD1[ii]] if 't' in MODE else ii) for p, ii in by.items()}; byT = {p: (ii if len(ii) else by[p]) for p, ii in byT.items()}
rq = np.random.default_rng(seed)
if 's' in MODE:
    Q = []
    for p in sorted(byR):
        for _ in range(2):
            c = int(rq.integers(0, 2)); jj = byE[p][col[byE[p]] == c]; jj = jj if len(jj) >= 5 else byE[p][col[byE[p]] == 1 - c]
            if len(jj) >= 5: Q.append((p, rq.choice(jj, min(int(rq.choice([5, 10, 15, 20])), len(jj)), replace=False)))
else: Q = [(p, rq.choice(byE[p], min(int(rq.choice([5, 10, 15, 20])), len(byE[p])), replace=False)) for p in sorted(byR) if len(byE[p]) >= 5 for _ in range(2)]
def games_of(r, p):
    if 'S' not in MODE: return byT[p]
    c = int(r.integers(0, 2)); ii = byT[p]; jj = ii[col[ii] == c]; jj = jj if len(jj) else ii[col[ii] == 1 - c]; return jj if len(jj) else ii
qy = np.array([py[p] for p, _ in Q]); qf = np.array([pf[p] for p, _ in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); QI = [i for _, i in Q]
q0 = np.load(f'{OUT}/q_k{K}_q{seed}{SUF}.npz'); assert (q0['qy'] == qy).all() and (q0['qp'] == qp).all() and (q0['qn'] == qn).all(), 'evaluation questions differ from the qset_big caches'
print(f'{cv}: {len(key)} games, {len(pls)} players, {len(Q)} evaluation questions (same as qset_big), sizes {np.bincount(qn, minlength=21)[[5, 10, 15, 20]].tolist()} of 5/10/15/20', flush=True)
f = lambda ii: question(ev, G, ii, evo, A, True); QF = np.stack([f(i) for i in QI]); R = {}
CS = [0.01, 0.03, 0.1, 0.3, 1.0]
for name, sizes in (('lin (sizes 1-n)', None), ('lin (sizes 5/10/15/20)', [5, 10, 15, 20])):
    fc = f'{OUT}/lin{"N" if sizes else ""}_{CT}k{K}_q{seed}{SUF}.npy'
    if os.path.exists(fc): R[name] = np.load(fc); continue
    r = np.random.default_rng(seed + 1000); TR = []; QREPS = int(os.environ.get('QREPS', '6'))
    for p in byT:
        for _ in range(QREPS): ii = games_of(r, p); TR.append((p, r.choice(ii, min(int(r.choice(sizes)), len(ii)) if sizes else int(r.integers(1, min(len(ii), 20) + 1)), replace=False)))
    F = np.stack([f(i) for _, i in TR]); Ty = np.array([py[p] for p, _ in TR]); Tp = np.array([p for p, _ in TR]); Tf = np.array([pf[p] for p, _ in TR]); pg = np.zeros((len(Q), NUM_CLASSES)); chosen = []
    for fd in range(5):
        m = qf == fd; inner = np.random.default_rng(100 * fd + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != fd) & ~isin; b = (Tf != fd) & isin
        sc = StandardScaler().fit(F[Tf != fd]); Xa, Xb = sc.transform(F[a]), sc.transform(F[b]); best = None
        for C in CS:
            lr = LogisticRegression(C=C, max_iter=3000).fit(Xa, Ty[a]); ll = -np.log(lr.predict_proba(Xb)[np.arange(b.sum()), Ty[b]] + 1e-9).mean()
            if best is None or ll < best[0]: best = (ll, C)
        lr = LogisticRegression(C=best[1], max_iter=3000).fit(sc.transform(F[Tf != fd]), Ty[Tf != fd]); pg[m] = lr.predict_proba(sc.transform(QF[m])); chosen.append(best[1])
    np.save(fc, pg); R[name] = pg; print(f'  {name}: micro {scores(decide(pg), qy).mean():.4f}  C per fold {chosen}  ({time.time() - t0:.0f}s)', flush=True)
# ---- pre-registered blends against the production form
ld = lambda n: np.load(f'{OUT}/{n}_{CT}k{K}_q{seed}{SUF}.npy'); g = (ld('gbm') + ld('gbmN')) / 2; s_ = (ld('set') + ld('setN')) / 2; l = (R['lin (sizes 1-n)'] + R['lin (sizes 5/10/15/20)']) / 2
R['GBM both'] = g; R['set both'] = s_; R['lin both'] = l; R['GBM 0.5 + set 0.5 (production)'] = .5 * g + .5 * s_; R['GBM 0.4 + set 0.4 + lin 0.2 (pre-registered)'] = .4 * g + .4 * s_ + .2 * l
R['GBM 0.5 + lin 0.5 (diagnostic)'] = .5 * g + .5 * l; R['GBM 0.45 + set 0.45 + lin 0.1 (diagnostic)'] = .45 * g + .45 * s_ + .1 * l
mt = f'{OUT}/set_{CT}mt0k{K}_q{seed}{SUF}.npy'
if os.path.exists(mt):
    sm = (s_ + (np.load(mt) + np.load(mt.replace('set_', 'setN_'))) / 2) / 2; R['GBM 0.5 + set(+mt0) 0.5 (production candidate)'] = .5 * g + .5 * sm; R['GBM 0.4 + set(+mt0) 0.4 + lin 0.2 (pre-registered)'] = .4 * g + .4 * sm + .2 * l
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, b, Z):
    o = [Z[a][ii].mean() - Z[b][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
for k in R:
    base = 'GBM 0.5 + set(+mt0) 0.5 (production candidate)' if 'set(+mt0)' in k and 'pre-registered' in k else 'GBM 0.5 + set 0.5 (production)'
    print(f'{k:52s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} | n5 {S[k][qn == 5].mean():.3f} n10 {S[k][qn == 10].mean():.3f} n15 {S[k][qn == 15].mean():.3f} n20 {S[k][qn == 20].mean():.3f}' + ('' if k == base else f' | vs {base.split(" (")[0]}: score {boot(k, base, S)} logloss {boot(k, base, L)}'), flush=True)
print(f'done ({time.time() - t0:.0f}s)'); print('QLIN_DONE', flush=True)
