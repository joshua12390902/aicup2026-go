"""Blends of stackers on the questions of pair_cv.py: question-level GBM5 per arm (cached in data_proc/exp/qprob), then probability means, paired over players against base.
  python experiments/blend_cv.py SEED
base1 is the control: same features as base, other LightGBM seeds and inner splits at both levels. Whatever base+base1 gains is plain variance reduction, available without a second KataGo pass.
m5 and fm5 compare random and fixed symmetry with that seed noise averaged out.
With SEED 0 also prints the single-game comparison over all games, tighter than the question simulation."""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays, lr_features_pool
from agg_compare import scores, macro
seed = int(sys.argv[1]); TF = 'data_proc/kata_gamesF.pkl'; CACHE = 'data_proc/exp/qprob'; os.makedirs(CACHE, exist_ok=True)
SET = sys.argv[sys.argv.index('--arms') + 1] if '--arms' in sys.argv else 'symmetry'
ARMS = {'base': ('runs/cv_AB_v5', None, 0), 'fixed': ('runs/cv_ABf_v5', TF, 0), 'fixedx': ('runs/cv_ABfx_v5', TF, 0), 'basex': ('runs/cv_ABx_v5', None, 0), 'base1': ('runs/cv_ABr1_v5', None, 10),
        'base2l': ('runs/cv_AB_v5', None, 10), 'r2': ('runs/cv_ABr2_v5', None, 20), 'r3': ('runs/cv_ABr3_v5', None, 30), 'r4': ('runs/cv_ABr4_v5', None, 40), 'm5': ('runs/cv_ABm5_v5', None, 0), 'fm5': ('runs/cv_ABfm5_v5', TF, 0),
        'f1': ('runs/cv_ABfr1_v5', TF, 10), 'f2': ('runs/cv_ABfr2_v5', TF, 20), 'f3': ('runs/cv_ABfr3_v5', TF, 30), 'f4': ('runs/cv_ABfr4_v5', TF, 40)}  # base2l: other seeds at the second level only; m5, fm5: first level averaged over 5 seeds
P5, F5 = 'base+base1+r2+r3+r4', 'fixed+f1+f2+f3+f4'
BLENDS = ['base+base2l', 'base+base1', 'base+fixed', 'base+base1+r2', P5, F5, 'fixed+f1', 'fixed+f1+f2', 'm5+fm5', P5 + '+' + F5, 'base+base1+fixed+f1']
if SET == 'allmoves':  # stackers whose cnn_ features come from every move of the game (experiments/run_allmoves.sh), against the capped ones
    ARMS = {k: v for k, v in ARMS.items() if k in ('base', 'base1', 'r2', 'r3', 'r4', 'fixed', 'f1', 'f2', 'f3', 'f4')}
    for k in range(5): ARMS[f'a{k}'] = (f'runs/cv_ABa{k}_v5', None, 10 * k); ARMS[f'fa{k}'] = (f'runs/cv_ABfa{k}_v5', TF, 10 * k)
    A5, FA5 = 'a0+a1+a2+a3+a4', 'fa0+fa1+fa2+fa3+fa4'; BLENDS = [P5, F5, P5 + '+' + F5, A5, FA5, A5 + '+' + FA5]
if SET == 'mismatch':  # test-day condition: stackers and question models trained on capped (48-move) logits, questions scored with all-move logits (oof_v5all.npz)
    ARMS = {k: v for k, v in ARMS.items() if k in ('base', 'base1', 'r2', 'r3', 'r4', 'fixed', 'f1', 'f2', 'f3', 'f4')}
    for k in list(ARMS): ARMS[k + 'M'] = ARMS[k] + ('oof_v5all.npz',)
    for k in range(5): ARMS[f'a{k}'] = (f'runs/cv_ABa{k}_v5', None, 10 * k); ARMS[f'fa{k}'] = (f'runs/cv_ABfa{k}_v5', TF, 10 * k)
    A5, FA5 = 'a0+a1+a2+a3+a4', 'fa0+fa1+fa2+fa3+fa4'; P5M, F5M = '+'.join(k + 'M' for k in P5.split('+')), '+'.join(k + 'M' for k in F5.split('+'))
    BLENDS = [P5, F5, P5 + '+' + F5, P5M, F5M, P5M + '+' + F5M, A5, FA5, A5 + '+' + FA5]
if SET == 'hsl':  # stackers with the fine-tuned human-SL outputs as extra features (experiments/chain_hsl_stack.sh) against the v5 all-moves stackers
    ARMS = {}
    for k in range(5): ARMS[f'a{k}'] = (f'runs/cv_ABa{k}_v5', None, 10 * k); ARMS[f'h{k}'] = (f'runs/cv_ABh{k}_v5', None, 10 * k)
    ARMS['base'] = ARMS['a0']; A5, H5 = 'a0+a1+a2+a3+a4', 'h0+h1+h2+h3+h4'; BLENDS = [A5, H5, A5 + '+' + H5]
if SET == 'v6':  # v6 CNN logits (all moves) against the v5 all-moves stackers (experiments/chain_v6stack.sh)
    ARMS = {}
    for k in range(5): ARMS[f'a{k}'] = (f'runs/cv_ABa{k}_v5', None, 10 * k); ARMS[f'v{k}'] = (f'runs/cv_ABa{k}_v6', None, 10 * k)
    ARMS['base'] = ARMS['a0']; A5, V5 = 'a0+a1+a2+a3+a4', 'v0+v1+v2+v3+v4'; BLENDS = [A5, V5, A5 + '+' + V5]
if SET == 'seq':  # stackers with the move-sequence Transformer's out-of-fold outputs as extra features (experiments/chain_seq_stack.sh; SEQ_NAME picks the run) against the v5 all-moves stackers
    ARMS = {}; SN = os.environ.get('SEQ_NAME', 'seq1'); T_ = '' if SN == 'seq1' else SN  # cache names: s0.. for seq1, <name>s0.. for other runs
    for k in range(5): ARMS[f'a{k}'] = (f'runs/cv_ABa{k}_v5', None, 10 * k); ARMS[f'{T_}s{k}'] = (f'runs/cv_ABs{k}_{SN}', None, 10 * k)
    ARMS['base'] = ARMS['a0']; A5, S5 = 'a0+a1+a2+a3+a4', '+'.join(f'{T_}s{k}' for k in range(5)); BLENDS = [A5, S5, A5 + '+' + S5]
if SET == 'seqarm':  # the sequence Transformer as its own pipeline (experiments/seq_as_arm.py; SEQ_ARMS=name,name): question models on its pooled evidence, question probabilities blended with the stackers
    ARMS = {}; QN = ['q_' + n for n in os.environ.get('SEQ_ARMS', 'seq1').split(',')]
    for k in range(5):
        ARMS[f'a{k}'] = (f'runs/cv_ABa{k}_v5', None, 10 * k)
        if os.path.exists(f'runs/cv_ABs{k}_seq1/oof.npz'): ARMS[f's{k}'] = (f'runs/cv_ABs{k}_seq1', None, 10 * k)
    for q in QN: ARMS[q] = (f'runs/cv_SEQ_{q[2:]}', None, 0)
    ARMS['base'] = ARMS['a0']; A5, S5 = 'a0+a1+a2+a3+a4', 's0+s1+s2+s3+s4'; BLENDS = [A5] + ([S5] if 's4' in ARMS else [])
    for q in QN: BLENDS += [A5 + ('+' + q) * 2, A5 + ('+' + q) * 5] + ([S5 + ('+' + q) * 2] if 's4' in ARMS else [])
    if len(QN) > 1: BLENDS += ['+'.join(QN), A5 + ''.join(('+' + q) * 2 for q in QN)]
if SET == 'v7':  # v7 (v6 + Bradley-Terry strength head) logits against the v5 and v6 all-moves stackers (experiments/chain_v7stack.sh)
    ARMS = {}
    for k in range(5): ARMS[f'a{k}'] = (f'runs/cv_ABa{k}_v5', None, 10 * k); ARMS[f'v{k}'] = (f'runs/cv_ABa{k}_v6', None, 10 * k); ARMS[f'w{k}'] = (f'runs/cv_ABa{k}_v7', None, 10 * k)
    ARMS['base'] = ARMS['a0']; A5, V5, W5 = 'a0+a1+a2+a3+a4', 'v0+v1+v2+v3+v4', 'w0+w1+w2+w3+w4'; BLENDS = [A5, V5, W5, A5 + '+' + W5, V5 + '+' + W5, A5 + '+' + V5 + '+' + W5]
TABS = ['data_proc/kata_gamesAx.pkl', 'data_proc/kata_gamesB_valx.pkl', 'data_proc/kata_gamesB_trx.pkl']  # as pair_cv.py, so base and fixed must reproduce its numbers
z0 = np.load(ARMS['base'][0] + '/oof.npz'); y, player, fold, key = z0['label'].astype(int), z0['player'], z0['fold'], z0['key']; N = np.arange(len(y)); pp0 = np.unique(player)
Ga = pool_arrays(pd.concat([pd.read_pickle(t) for t in TABS]).drop_duplicates('key').set_index('key').loc[key].reset_index()); Gb = pool_arrays(pd.read_pickle(TF).set_index('key').loc[key].reset_index())
by = {int(p): g.values for p, g in pd.Series(N).groupby(player)}; rng = np.random.default_rng(seed); Q = []; TR = []
for p, ii in by.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
for p, ii in by.items():
    for _ in range(6):
        n = int(rng.integers(1, len(ii) + 1)); TR.append((p, rng.choice(ii, n, replace=False)))
Ty = np.array([y[i[0]] for _, i in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); qy = np.array([y[i[0]] for _, i in Q]); qf = np.array([fold[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); pls = np.unique(Tp)
def gbm(F, QF, off):
    pg = np.zeros((5, len(Q), NUM_CLASSES))
    for f in range(5):
        m = qf == f
        for s in range(5):
            inner = np.random.default_rng(100 * f + s + 1 + off).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != f) & ~isin; b = (Tf != f) & isin
            bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1 + off), lgb.Dataset(F[a], Ty[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[s, m] = bst.predict(QF[m])
    return pg.mean(0)
def game(name):
    cv = ARMS[name][0]; z = np.load(cv + '/oof.npz'); assert (z['key'] == key).all() and (z['fold'] == fold).all(), cv; return z['probs'], json.load(open(cv + '/meta.json'))
def arm(name):
    f = f'{CACHE}/{name}_q{seed}.npy'
    if os.path.exists(f): return np.load(f)
    P, M = game(name); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); ev = np.log(P + 1e-9) - np.log(pri[fold]); G = Gb if ARMS[name][1] else Ga; evq = ev
    if len(ARMS[name]) > 3:  # question side scored with the alternative out-of-fold file, question models still trained on the original
        za = np.load(ARMS[name][0] + '/' + ARMS[name][3]); assert (za['key'] == key).all(); evq = np.log(za['probs'] + 1e-9) - np.log(pri[fold])
    R = gbm(np.stack([lr_features_pool(ev[i], G, i) for _, i in TR]), np.stack([lr_features_pool(evq[i], G, i) for _, i in Q]), ARMS[name][2]); np.save(f, R); return R
def boot(idx, keys, a, b, it=2000):
    r = np.random.default_rng(0); o = []
    for _ in range(it):
        ii = np.concatenate([idx[p] for p in r.choice(keys, len(keys))]); o.append(a[ii].mean() - b[ii].mean())
    return f'{np.mean(o):+.4f} [{np.percentile(o,2.5):+.4f}, {np.percentile(o,97.5):+.4f}]'
if seed == 0:
    ia = {p: by[int(p)] for p in pp0}; ca = (z0['probs'].argmax(1) == y).astype(float); la = -np.log(z0['probs'][N, y] + 1e-9)
    for k in {'symmetry': ['fm5', 'm5'], 'allmoves': ['a0', 'fa0'], 'v6': ['v0'], 'mismatch': ['a0'], 'hsl': ['h0'], 'v7': ['v0', 'w0'], 'seq': [k for k in ARMS if k.endswith('s0')], 'seqarm': [k for k in ARMS if k.startswith('q_')]}[SET]:
        P, _ = game(k); c = (P.argmax(1) == y).astype(float); l = -np.log(P[N, y] + 1e-9)
        print(f'single game {k:7s} acc {ca.mean():.4f} -> {c.mean():.4f} ({boot(ia, pp0, c, ca)})  logloss {la.mean():.4f} -> {l.mean():.4f} ({boot(ia, pp0, l, la)})', flush=True)
R = {k: arm(k) for k in ARMS}
for b in BLENDS: R[b] = np.mean([R[k] for k in b.split('+')], 0)
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}
for k, v in R.items():
    d = '' if k == 'base' else f'  - base: score {boot(idx, pp, S[k], S["base"])}  logloss {boot(idx, pp, L[k], L["base"])}'
    print(f'{k:24s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} exact {(decide(v) == qy).mean():.3f}{d}', flush=True)
PAIRS = {'symmetry': lambda: [(F5, P5), (P5 + '+' + F5, P5), (P5 + '+' + F5, F5)], 'allmoves': lambda: [(A5, P5), (FA5, F5), (A5 + '+' + FA5, P5 + '+' + F5)], 'v6': lambda: [(V5, A5), (A5 + '+' + V5, A5)],
         'mismatch': lambda: [(P5M, P5), (F5M, F5), (P5M + '+' + F5M, P5 + '+' + F5), (A5 + '+' + FA5, P5M + '+' + F5M)], 'hsl': lambda: [(H5, A5), (A5 + '+' + H5, A5)], 'seq': lambda: [(S5, A5), (A5 + '+' + S5, A5)], 'seqarm': lambda: [(b, A5) for b in BLENDS if b != A5] + [(q, A5) for q in QN], 'v7': lambda: [(W5, A5), (W5, V5), (A5 + '+' + W5, A5), (V5 + '+' + W5, V5), (A5 + '+' + V5 + '+' + W5, A5)]}[SET]()  # lazily: each set defines its own names
for a, b in PAIRS: print(f'{a} - {b}: score {boot(idx, pp, S[a], S[b])}  logloss {boot(idx, pp, L[a], L[b])}', flush=True)
