"""High-powered check of the set model against / with the question GBM: evaluation questions from ALL 8,007 players (every player has 20
analysed games after round C; the questions of blend_cv.py only cover the 1,137 players with >= 9 games in rounds A+B), test-like sizes
5/10/15/20, two questions per player. Fold-crossed over the stacker's player folds; question GBM as production (5 seeds; sizes 1-n and
5/10/15/20), set model with the defaults of src/fit_qset.py (3 seeds per fold; sizes 1-20 and 5/10/15/20).
  MODE '': all games; 'e': evaluation questions from handicap <= 1 games only (the test has no handicap >= 2 game); 'te': training questions too.
  python experiments/qset_big.py SEED [k] [-|e|te] [C3|D1|D2]    pipeline runs/cv_AB<TAG>d{k}_v5 + runs/cv_AB<TAG>o{k}; probabilities saved in data_proc/exp/qbig/
The evaluation questions are always drawn from the games of the C3 pipeline (in its row order), so every TAG answers exactly the same questions
(paired comparison of pipelines with experiments/qbig_cmp.py); the question models are trained on all the games of the TAG's own tables.
MODE letters: e evaluation questions from handicap <= 1 games; t training questions too; s evaluation questions of ONE colour (as the test:
random colour per question, the other one if it has < 5 games); S training questions of one colour. REF (5th argument, default C3): the
pipeline whose games the evaluation questions are drawn from (D1 / D2 have 30 / 40 games per player, i.e. same-colour questions up to 15 / 20).
PFRAC=0.5 python experiments/qset_big.py 0 0 e P50C3: learning curve over players (stackers of stack_cv.py --train-frac 0.5, question models on the same half).
TAG MC3 / NC3 (MD1 ...): pseudo-pipelines of experiments/nn_stack.py (per-game MLP mixed with / instead of the stacker) on the tables of C3 (D1 ...)."""
import sys, json, os, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb, torch, torch.nn as nn, warnings
warnings.filterwarnings('ignore')
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays
from qfeat import arrays, question, chan
from qset import QSet, tokens, normalise, pad, predict
from agg_compare import scores, macro
seed = int(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 0; MODE = sys.argv[3] if len(sys.argv) > 3 else ''; MODE = '' if MODE == '-' else MODE; TAG = sys.argv[4] if len(sys.argv) > 4 else 'C3'; TAGP = '' if TAG == 'C3' else TAG; SWAP = os.environ.get('SWAP', ''); XCH = [c_ for c_ in os.environ.get('XCH', '').split(',') if c_]; PAR = os.environ.get('PAR', '') not in ('', '0'); H1S = os.environ.get('H1S', '') not in ('', '0'); CT = TAGP + ('sw' if SWAP else '') + (('x' + os.environ.get('XTAG', 'ch')) if XCH or PAR or H1S else '') + os.environ.get('QLOSS', ''); REF = sys.argv[5] if len(sys.argv) > 5 else 'C3'; SUF = MODE + ('' if REF == 'C3' else 'R' + REF); dev = 'cuda'; torch.set_num_threads(4); OUT = 'data_proc/exp/qbig'; os.makedirs(OUT, exist_ok=True); t0 = time.time()
SZ = [int(x_) for x_ in os.environ.get('QS', '5,10,15,20').split(',')]; CAP = max(SZ); SUF = SUF + (f'Z{CAP}' if os.environ.get('QS') else '')   # QS=5,10,20,30,40 (2026-11-11): other question sizes for evaluation and training (cap of the 1..n variant = the largest); caches get 'Z<cap>'. Used to measure the score at 30 / 40 games.
# XCH=<run>,<run>,... XTAG=<name> (E20, 2026-11-11): extra evidence channels = out-of-fold probabilities of other first-level stackers on the same rows (e.g. one game phase or one feature type each; experiments/run_channels.sh); each adds chan() features to the question GBMs and 10 token dimensions to the set models; caches get 'x<XTAG>'
# SWAP=<stacker run with oof_swap.npz> (E17, experiments/swap_evidence.py): a third evidence channel = the opponent scored as the player (role-swapped row); caches get 'sw'
GBMP = eval('dict(' + os.environ.get('GBMP', '') + ')'); assert not GBMP or ('G' in os.environ.get('XTAG', '') and not os.environ.get('QLOSS')), 'GBMP (2026-11-18: overrides of the question-GBM parameters, e.g. GBMP=num_leaves=31,min_data_in_leaf=40) needs its own XTAG containing G: the caches are keyed by the XTAG only'
OWN = os.environ.get('OWN', '') == '1'   # review 2026-11-08 (models #3), E15: TAG C1 / F (tables A+B+C1 / A+B fixed symmetry, <= 16 games per player) answer the C3 questions; the evidence of a game missing from the TAG's tables comes from the TAG's first-level models of the player's own fold (they never saw the player: valid OOF, and the same models as on test day); the question models train on the TAG's own games only, as production. Caches get the suffix 'own'.
if OWN:
    assert TAG in ('C1', 'F', 'C3', 'D1') and REF in ('C3', 'D1', 'D2') and K == 0 and TAG != REF and (TAG != 'F' or REF == 'C3') and (TAG, REF) != ('D1', 'C3'), 'OWN=1: TAG C1 / F answer the C3 questions; since 2026-11-15 TAG C1 / C3 / D1 can also answer the D1 / D2 questions (longer questions; no fixed-symmetry features for those games, so not F), K 0'; CT = TAG + 'own' + (('x' + os.environ.get('XTAG', 'ch')) if XCH else '') + os.environ.get('QLOSS', '')   # 2026-11-15: OWN with XCH = a channel on the rows of runs/cv_ABC3d0_v5 (e.g. runs/cv_ABC3oidt2wp0: the opponent-identity channel does not depend on the KataGo pipeline)
    from stack import add_cnn
    cv, ch = ('runs/cv_ABf_v5', 'runs/cv_ABfo0') if TAG == 'F' else (f'runs/cv_AB{TAG}d0_v5', f'runs/cv_AB{TAG}o0'); SETS = {'C3': ('C1', 'C2', 'C3'), 'D1': ('C1', 'C2', 'C3', 'D1'), 'D2': ('C1', 'C2', 'C3', 'D1', 'D2')}[REF]
    z = np.load(f'runs/cv_AB{REF}d0_v5/oof.npz'); key = z['key'].astype(int); y, player, fold = z['label'].astype(int), z['player'], z['fold']
    tabs = ['data_proc/kata_gamesF.pkl', 'data_proc/kata_gamesFC.pkl'] if TAG == 'F' else ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl'] + [f'data_proc/kata_games{t_}.pkl' for t_ in SETS]
    T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index(); LG = {}
    for t_ in SETS: c_ = np.load(f'data_proc/cnn_logits_v5all_{t_}.npz'); lg_, ks_ = c_['logits'], c_['key']; LG.update({int(k): lg_[i] for i, k in enumerate(ks_)})   # 2026-11-15: read each array ONCE - c_['logits'][i] inside the loop re-read the whole array for every game and every row view kept its own copy alive (about 114 GB in total: OOM-killed next to other jobs)
    def own_probs(c):
        zz = np.load(c + '/oof.npz'); M = json.load(open(c + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); pos_ = {int(k): i for i, k in enumerate(zz['key'])}
        inn = np.array([int(k) in pos_ for k in key]); P = np.zeros((len(key), NUM_CLASSES)); P[inn] = zz['probs'][[pos_[int(k)] for k in key[inn]]]; assert (zz['fold'][[pos_[int(k)] for k in key[inn]]] == fold[inn]).all()
        miss = ~inn; D = T[miss].reset_index(drop=True).copy()
        if M['cnn']: D = add_cnn(D, np.stack([LG[int(k)] for k in D['key']]))   # all-move CNN logits, as on test day
        for fd in range(5):
            m = fold[miss] == fd; rows = np.flatnonzero(miss)[m]; ms = sorted(f_ for f_ in os.listdir(c) if f_.startswith(f'model_f{fd}_') and f_.endswith('.txt')); assert ms, (c, fd)
            if m.any(): P[rows] = np.mean([lgb.Booster(model_file=os.path.join(c, f_)).predict(D[M['features']].values[m].astype(np.float32)) for f_ in ms], 0)
        print(f'  {c}: {inn.sum()} games OOF, {miss.sum()} from the own-fold models (acc on them {(P[miss].argmax(1) == y[miss]).mean():.4f}; {REF} OOF on the same games {(z["probs"][miss].argmax(1) == y[miss]).mean():.4f})', flush=True)
        return P, np.log(P + 1e-9) - np.log(pri[fold]), inn
    P_, ev, inn = own_probs(cv); _, evo, _ = own_probs(ch); G = pool_arrays(T); A = arrays(T, P_)
    by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; pls = np.array(sorted(by)); py = {p: int(y[by[p][0]]) for p in pls}; pf = {p: int(fold[by[p][0]]) for p in pls}
    own = {p: ii[inn[ii]] for p, ii in by.items()}   # the TAG's own games of every player (training questions)
else:
    tabs = ['data_proc/kata_gamesF.pkl', 'data_proc/kata_gamesFC.pkl'] if TAG == 'FC3' else ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl'] + [f'data_proc/kata_games{t}.pkl' for t in {'C3': ('C1', 'C2', 'C3'), 'D1': ('C1', 'C2', 'C3', 'D1'), 'D2': ('C1', 'C2', 'C3', 'D1', 'D2')}[TAG[-2:]]]; cv, ch = f'runs/cv_AB{TAG}d{K}_v5', f'runs/cv_AB{TAG}o{K}'
    def ev_of(c):
        z = np.load(c + '/oof.npz'); M = json.load(open(c + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); return z, np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']])
    z, ev = ev_of(cv); zc, evo = ev_of(ch); key = z['key'].astype(int); assert (zc['key'] == z['key']).all(); y, player, fold = z['label'].astype(int), z['player'], z['fold']
    T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T); A = arrays(T, z['probs'])
    by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; pls = np.array(sorted(by)); py = {p: int(y[by[p][0]]) for p in pls}; pf = {p: int(fold[by[p][0]]) for p in pls}
    if SWAP: zs = np.load(SWAP + '/oof_swap.npz'); Ms = json.load(open(SWAP + '/meta.json')); assert (zs['key'].astype(int) == key).all() and (zs['fold'] == fold).all(); evs = np.log(zs['probs'] + 1e-9) - np.log(np.array([Ms['fold_priors'][str(k)] for k in range(5)])[zs['fold']])
assert not (SWAP and OWN)   # XCH + OWN (2026-11-15, review of the d1qz build): the production blend has the C1 / F groups with the channel; their question models train on short questions
EX = []
for c_ in XCH:
    zx = np.load(c_ + '/oof.npz'); Mx = json.load(open(c_ + '/meta.json')); assert (zx['key'].astype(int) == key).all() and (zx['fold'] == fold).all(), f'{c_}: other rows or folds than {cv}'
    EX.append(np.log(zx['probs'] + 1e-9) - np.log(np.array([Mx['fold_priors'][str(k_)] for k_ in range(5)])[zx['fold']]))
# E24 (2026-11-11, rating-systems research agent P1): PAR=1 XTAG=par - winner by move-count parity. An online game ends when the side to move resigns or loses on time, so the
# side that played the LAST move won (meaningless for games counted to the end: passes are not in the SGF). Until now the only result the question models saw was the engine's
# evaluation of the final position (A['WR']); the two agree in 79% of the even games. Question GBMs get 9 pooled features, the set tokens one more scalar. Caches *_x<XTAG>*.
if PAR:
    PW = (((A['NM'].astype(int) - 1 + (A['HD'] >= 2).astype(int)) & 1) == A['COL'].astype(int)).astype(float); EW = (A['WR'] > .5).astype(float)
    def parq(ii):
        pw, ew, h0, h1, sh = PW[ii], EW[ii], A['HD'][ii] == 0, A['HD'][ii] == 1, A['NM'][ii] < 250; m_ = lambda x, s_: x[s_].mean() if s_.any() else np.nan
        return np.array([pw.mean(), m_(pw, h0), m_(pw, h1), (pw * ew).mean(), (pw * (1 - ew)).mean(), ((1 - pw) * ew).mean(), m_(pw, sh), sh.mean(), m_(pw, sh & h0)])
    print(f'PAR: parity winner = engine winner in {(PW == EW)[A["HD"] == 0].mean():.3f} of the even games; parity win rate {PW[A["HD"] < 2].mean():.3f}, engine {EW[A["HD"] < 2].mean():.3f}', flush=True)
# E25 (2026-11-11, audit agent item 2): H1S=1 - direction of the handicap-1 games. In a handicap-1 game (no komi) Black is the lower-ranked side by one rank, but hd_signed is 0
# for HD <= 1, so the question models never saw whether the opponents of a question's HD1 games rank above or below the player (test questions are single-colour, training questions
# mix colours). Per game hs1 = +1 (player is Black = the lower-ranked side), -1 (White), 0 (even game). Question GBMs: signed share, Black-HD1 share, White-HD1 share; set tokens: hs1.
if H1S:
    HS1 = np.where(A['HD'] == 1, np.where(A['COL'] == 0, 1., -1.), 0.)
    def h1q(ii): h_ = HS1[ii]; return np.array([h_.mean(), (h_ > 0).mean(), (h_ < 0).mean()])
    print(f'H1S: handicap-1 games {np.mean(A["HD"] == 1):.3f} of all games; player is Black in {np.mean(HS1[A["HD"] == 1] > 0):.3f} of them', flush=True)
PF = float(os.environ.get('PFRAC', '1')); keep = set(pls.tolist()) if PF >= 1 else set(np.random.default_rng(777).permutation(pls)[:int(PF * len(pls))].tolist())   # PFRAC < 1: learning curve over players - the question models see only this subset (the one of stack_cv.py --train-frac); use a TAG like P50C3 (stackers runs/cv_ABP50C3d{k}_v5, cv_ABP50C3o{k})
ORD = os.environ.get('QLOSS', '') == 'ord'   # QLOSS=ord: ordinal question models (9 cumulative P(y > k) instead of 10-class softmax; PLAN 2026-11-07 direction 4); caches get the suffix 'ord'
SD = os.environ.get('QLOSS', '') == 'sd'   # QLOSS=sd (2026-11-08 21:10, user request): self-distillation = player-level label refinement. For every evaluation fold fd the training players (pf != fd) get a teacher posterior from cross-fitted set models (for each other fold g: SD_NT teachers trained on the players outside {fd, g}, predicting the player's question of all (<= 20) training games), so no teacher ever saw the evaluation players; the students are the production set models (same seeds, same batches) trained on (1 - a) * one-hot(label) + a * teacher. Caches set{N}_<TAG>sd<100a>k..., GBM caches copied from the base run; teacher posteriors in sdT{N}_<TAG>k....npz
if SD:
    assert not ORD; SD_ALPHAS = [float(a) for a in os.environ.get('SD_ALPHA', '0.5,0.3,0.7').split(',')]; SD_NT = int(os.environ.get('SD_NT', '2')); CTB = CT[:-2]; aa = lambda a: f'sd{int(round(a * 100)):02d}'
PLN = int(os.environ.get('PL', '0')); SDG = float(os.environ.get('SDG', '0')); SDM = float(os.environ.get('SDM', '0')); aa_ = lambda a: f'{int(round(a * 100)):02d}'   # E16b (2026-11-11): soft targets (1 - a) one-hot + a teacher for the question GBMs (SDG=a, rows expanded per class with weights; caches gbm*_<CT>g<100a>) and for the multi-task set models (QLOSS=mt0 SDM=a; soft CE + soft Gaussian NLL; caches <CT>sdm<100a>); teachers = the cached cross-fitted set-model posteriors of the QLOSS=sd run (sdT*.npz)
if SDM: assert os.environ.get('QLOSS', '').startswith('mt'); CT = CT + 'sdm' + aa_(SDM)
CTG = CT   # cache tag of the question GBMs (unchanged by PL: the pseudo-label simulation only retrains the set models)
if PLN: CT = CT + f'pl{PLN}'
def teacher(sizes):
    z_ = np.load(f'{OUT}/sdT{"N" if sizes else ""}_{TAGP}k{K}_q{seed}{SUF}.npz'); return {(int(p_), int(f_)): q_ for p_, f_, q_ in zip(z_['player'], z_['fold_eval'], z_['post'])}
def cum_to_probs(c):
    """c [..., 9] = P(y > k), k = 0..8 -> class probabilities (monotone fix, floor 1e-4, renormalised)."""
    c = np.minimum.accumulate(np.clip(c, 0, 1), axis=-1); p = np.concatenate([1 - c[..., :1], c[..., :-1] - c[..., 1:], c[..., -1:]], -1); p = np.maximum(p, 1e-4); return p / p.sum(-1, keepdims=True)
zr = np.load(f'runs/cv_AB{REF}d{K}_v5/oof.npz'); pos = {int(k): i for i, k in enumerate(key)}; rowR = np.array([pos[int(k)] for k in zr['key']]); byR = {int(p): rowR[g.values] for p, g in pd.Series(np.arange(len(rowR))).groupby(zr['player'])}   # the games of REF, in its row order
assert TAG != REF or (rowR == np.arange(len(key))).all(); col = T['color'].values.astype(int)
HD1 = A['HD'] < 2; byE = {p: (ii[HD1[ii]] if 'e' in MODE else ii) for p, ii in byR.items()}; byT = {p: (ii[HD1[ii]] if 't' in MODE else ii) for p, ii in (own if OWN else by).items()}; byT = {p: (ii if len(ii) else by[p]) for p, ii in byT.items()}
rq = np.random.default_rng(seed)
if 's' in MODE:   # one colour per question
    Q = []
    for p in sorted(byR):
        for _ in range(2):
            c = int(rq.integers(0, 2)); jj = byE[p][col[byE[p]] == c]; jj = jj if len(jj) >= 5 else byE[p][col[byE[p]] == 1 - c]
            if len(jj) >= 5: Q.append((p, rq.choice(jj, min(int(rq.choice(SZ)), len(jj)), replace=False)))
else: Q = [(p, rq.choice(byE[p], min(int(rq.choice(SZ)), len(byE[p])), replace=False)) for p in sorted(byR) if len(byE[p]) >= 5 for _ in range(2)]
def games_of(r, p):   # games a training question of player p is drawn from
    if 'S' not in MODE: return byT[p]
    c = int(r.integers(0, 2)); ii = byT[p]; jj = ii[col[ii] == c]; jj = jj if len(jj) else ii[col[ii] == 1 - c]; return jj if len(jj) else ii
qy = np.array([py[p] for p, _ in Q]); qf = np.array([pf[p] for p, _ in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); QI = [i for _, i in Q]
fq = f'{OUT}/q_k{K}_q{seed}{SUF}.npz'
if os.path.exists(fq): z_ = np.load(fq); assert all(np.array_equal(z_[c], v) for c, v in (('qy', qy), ('qp', qp), ('qn', qn))), f'{fq}: different evaluation questions than the cached run (the caches of other TAGs would not be comparable)'   # review 2026-11-08
else: ft_ = f'{fq}.{os.getpid()}.tmp.npz'; np.savez(ft_, qy=qy, qp=qp, qn=qn); os.replace(ft_, fq)   # written once, atomically (review 2026-11-16: two arms evaluated at the same time rewrote the same file while the other read it)
print(f'{cv}: {len(key)} games, {len(pls)} players, {len(Q)} evaluation questions (from the games of {REF}, mode "{MODE}"), sizes {np.bincount(qn, minlength=CAP + 1)[SZ].tolist()} of {'/'.join(map(str, SZ))}, mean {qn.mean():.1f}', flush=True)
R = {}
# ---- question GBMs (qfeat version 2), production settings
f = lambda ii: np.concatenate([question(ev, G, ii, evo, A, True)] + ([chan(evs, A['HD'], ii)] if SWAP else []) + [chan(E_, A['HD'], ii) for E_ in EX] + ([parq(ii)] if PAR else []) + ([h1q(ii)] if H1S else [])); QF = np.stack([f(i) for i in QI])
for name, sizes in (('GBM (sizes 1-n)', None), ('GBM (sizes 5/10/15/20)', SZ)):
    fc = f'{OUT}/gbm{"N" if sizes else ""}_{CTB if SD else CTG}{("g" + aa_(SDG)) if SDG else ""}k{K}_q{seed}{SUF}.npy'
    if os.path.exists(fc): R[name] = np.load(fc); continue
    r = np.random.default_rng(seed + 1000); TR = []; QREPS = int(os.environ.get('QREPS', '6'))   # simulated training questions per player (production 6; QREPS=18 -> QLOSS=r18 caches)
    for p in (p_ for p_ in byT if p_ in keep):
        for _ in range(QREPS): ii = games_of(r, p); TR.append((p, r.choice(ii, min(int(r.choice(sizes)), len(ii)) if sizes else int(r.integers(1, min(len(ii), CAP) + 1)), replace=False)))   # <= 20 games, as fit_agg_gbm.py
    F = np.stack([f(i) for _, i in TR]); Ty = np.array([py[p] for p, _ in TR]); Tp = np.array([p for p, _ in TR]); Tf = np.array([pf[p] for p, _ in TR]); pg = np.zeros((len(Q), NUM_CLASSES))
    TS = teacher(sizes) if SDG else None
    for fd in range(5):
        m = qf == fd
        for s in range(5):
            inner = np.random.default_rng(100 * fd + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); a = (Tf != fd) & ~isin; b = (Tf != fd) & isin
            if ORD:
                prm = dict(objective='binary', learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=4, seed=s + 1)
                cm = np.stack([lgb.train(prm, lgb.Dataset(F[a], (Ty[a] > k).astype(float)), 2000, valid_sets=[lgb.Dataset(F[b], (Ty[b] > k).astype(float))], callbacks=[lgb.early_stopping(100, verbose=False)]).predict(QF[m]) for k in range(NUM_CLASSES - 1)], -1); pg[m] += cum_to_probs(cm) / 5; continue
            if SDG:
                ia = np.flatnonzero(a); q_ = np.stack([SDG * TS[(int(Tp[i]), fd)] + (1 - SDG) * np.eye(NUM_CLASSES)[Ty[i]] for i in ia]); q_ = np.where(q_ >= .01, q_, 0); q_ /= q_.sum(1, keepdims=True); rr_, cc_ = np.nonzero(q_)
                bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=180, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=4, seed=s + 1), lgb.Dataset(F[ia][rr_], cc_, weight=q_[rr_, cc_]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[m] += bst.predict(QF[m]) / 5; continue
            bst = lgb.train({**dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=4, seed=s + 1), **GBMP}, lgb.Dataset(F[a], Ty[a]), 2000, valid_sets=[lgb.Dataset(F[b], Ty[b])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[m] += bst.predict(QF[m]) / 5
    np.save(fc, pg); R[name] = pg; print(f'  {name}: micro {scores(decide(pg), qy).mean():.4f}  ({time.time() - t0:.0f}s)', flush=True)
# ---- set models, defaults of src/fit_qset.py
X = tokens(ev, evo, G, A); X = np.concatenate([X] + ([evs.astype(X.dtype)] if SWAP else []) + [E_.astype(X.dtype) for E_ in EX] + ([PW[:, None].astype(X.dtype)] if PAR else []) + ([HS1[:, None].astype(X.dtype)] if H1S else []), 1); Xt = torch.tensor(normalise(X, X.mean(0), X.std(0)), device=dev)
if ORD:
    def mk_ord(model): model.head[-1] = nn.Linear(model.head[-1].in_features, NUM_CLASSES - 1).to(dev); return model
    CUMT = torch.tensor([[float(y_ > k) for k in range(NUM_CLASSES - 1)] for y_ in range(NUM_CLASSES)], device=dev)
    def loss_fn(logits, yt): return nn.functional.binary_cross_entropy_with_logits(logits, CUMT[yt])
    @torch.no_grad()
    def predict(models, Xt_, qs, bs=2048):
        out = np.zeros((len(qs), NUM_CLASSES))
        for m_ in models:
            m_.eval()
            for k in range(0, len(qs), bs): x, mk = pad(Xt_, qs[k:k + bs]); out[k:k + bs] += cum_to_probs(m_(x, mk).float().sigmoid().cpu().numpy()) / len(models)
        return out
else:
    mk_ord = lambda model: model
    def loss_fn(logits, yt): return nn.functional.cross_entropy(logits, yt)
MT = os.environ.get('QLOSS', '').startswith('mt')   # QLOSS=mt: multi-task set model (experiments/mt_framework.py): softmax + SupCon over players (two disjoint views) + heteroscedastic rank regression with small-loss filter
if MT:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mt_framework import MTSet, MTLoss, mt_probs
    MT_CFG = dict(lam_a=float(os.environ.get('MT_LAM_A', '0.3')), lam_b=float(os.environ.get('MT_LAM_B', '0.5')), drop_frac=float(os.environ.get('MT_DROP', '0.2')), warmup=int(os.environ.get('MT_WARMUP', '400'))); MT_WG = float(os.environ.get('MT_WG', '0.3'))
    @torch.no_grad()
    def predict(models, Xt_, qs, bs=2048):
        out = np.zeros((len(qs), NUM_CLASSES))
        for m_ in models:
            m_.eval()
            for k in range(0, len(qs), bs): x, mk = pad(Xt_, qs[k:k + bs]); out[k:k + bs] += mt_probs(m_(x, mk), MT_WG).cpu().numpy() / len(models)
        return out
def fit(cand, sd_, sizes, steps=2000, every=100, lr=1e-3, drop=.2, bs=512, soft=None, extra=None):
    def draw(r, p): ii = games_of(r, p); return r.choice(ii, min(int(r.choice(sizes)) if sizes else int(r.integers(1, CAP + 1)), len(ii)), replace=False)
    r = np.random.default_rng(sd_); inner = set(r.choice(cand, int(.15 * len(cand)), replace=False).tolist()); trp = np.array([p for p in cand if p not in inner]); inn = sorted(inner); trp = np.concatenate([trp, np.asarray(extra, trp.dtype)]) if extra is not None and len(extra) else trp; ST = torch.tensor(np.stack([soft[p] for p in trp]), dtype=torch.float32, device=dev) if soft is not None else None
    rv = np.random.default_rng(7); VQ = [draw(rv, p) for p in inn for _ in range(6)]; Vy = np.array([py[p] for p in inn for _ in range(6)])
    torch.manual_seed(sd_); model = MTSet(X.shape[1], 96, 2, drop).to(dev) if MT else mk_ord(QSet(X.shape[1], 96, 2, drop).to(dev)); crit = MTLoss(**MT_CFG).to(dev) if MT else None; opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.05); sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=.05); best = (9., None, 0)
    for step in range(1, steps + 1):
        model.train()
        if MT:
            ixm = r.choice(len(trp), bs // 2); pp = trp[ixm]; q1 = [draw(r, p) for p in pp]; q2 = []   # same RNG stream as r.choice(trp, bs // 2)
            for p, a_ in zip(pp, q1): rest = np.setdiff1d(games_of(r, p), a_); q2.append(r.choice(rest, min(int(r.choice(sizes)) if sizes else int(r.integers(1, CAP + 1)), len(rest)), replace=False) if len(rest) >= 3 else draw(r, p))
            x, mk = pad(Xt, q1 + q2); yt = torch.tensor([py[p] for p in pp] * 2, device=dev); pid = torch.arange(len(pp), device=dev).repeat(2); loss, _ = crit(model(x, mk), yt, pid, step) if soft is None else crit(model(x, mk), yt, pid, step, soft=ST[ixm].repeat(2, 1))
        else: ix = r.choice(len(trp), bs); pp = trp[ix]; x, mk = pad(Xt, [draw(r, p) for p in pp]); loss = loss_fn(model(x, mk), torch.tensor([py[p] for p in pp], device=dev)) if soft is None else -(ST[ix] * torch.log_softmax(model(x, mk), 1)).sum(1).mean()   # same RNG stream as r.choice(trp, bs)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step()
        if step % every == 0:
            pv = predict([model], Xt, VQ); ll = -np.log(pv[np.arange(len(Vy)), Vy] + 1e-9).mean()
            if ll < best[0]: best = (ll, {k: v.detach().clone() for k, v in model.state_dict().items()}, step)
    model.load_state_dict(best[1]); return model
for name, sizes in (('set (sizes 1-20)', None), ('set (sizes 5/10/15/20)', SZ)):
    if SD:
        N_ = "N" if sizes else ""; fcs = {a: f'{OUT}/set{N_}_{CTB}{aa(a)}k{K}_q{seed}{SUF}.npy' for a in SD_ALPHAS}
        if all(os.path.exists(f_) for f_ in fcs.values()):
            for a in SD_ALPHAS: R[f'{name} {aa(a)}'] = np.load(fcs[a])
            continue
        PS = {a: np.zeros((len(Q), NUM_CLASSES)) for a in SD_ALPHAS}; TP = {}
        for fd in range(5):
            m = np.flatnonzero(qf == fd); trainers = [p for p in pls if pf[p] != fd and p in keep]; soft = {}
            for g in range(5):
                if g == fd: continue
                cand_g = np.array([p for p in trainers if pf[p] != g]); tgt = [p for p in trainers if pf[p] == g]
                tm = [fit(cand_g, 1000 * seed + 100 * fd + 60 + 4 * g + s + (20 if sizes else 0), sizes) for s in range(SD_NT)]
                P = predict(tm, Xt, [byT[p] if len(byT[p]) <= 20 else np.random.default_rng(p).choice(byT[p], 20, replace=False) for p in tgt])
                for p, pr in zip(tgt, P): soft[p] = pr
            TP[fd] = soft; tl = np.array([py[p] for p in trainers]); tp_ = np.stack([soft[p] for p in trainers])
            print(f'  teacher {name} fold {fd}: {len(trainers)} training players, argmax = label {(tp_.argmax(1) == tl).mean():.3f}, mean p(label) {tp_[np.arange(len(tl)), tl].mean():.3f}, |argmax - label| >= 2: {(np.abs(tp_.argmax(1) - tl) >= 2).mean():.3f}  ({time.time() - t0:.0f}s)', flush=True)
            for a in SD_ALPHAS:
                st = {p: (1 - a) * np.eye(NUM_CLASSES)[py[p]] + a * soft[p] for p in trainers}
                ms = [fit(np.array(trainers), 1000 * seed + 100 * fd + s + 1 + (50 if sizes else 0), sizes, soft=st) for s in range(3)]; PS[a][m] = predict(ms, Xt, [QI[j] for j in m])
                print(f'  {name} {aa(a)} fold {fd}: micro {scores(decide(PS[a][m]), qy[m]).mean():.4f}  ({time.time() - t0:.0f}s)', flush=True)
        for a in SD_ALPHAS: np.save(fcs[a], PS[a]); R[f'{name} {aa(a)}'] = PS[a]
        np.savez(f'{OUT}/sdT{N_}_{CTB}k{K}_q{seed}{SUF}.npz', player=np.array([p for fd in TP for p in TP[fd]]), fold_eval=np.array([fd for fd in TP for p in TP[fd]]), post=np.stack([TP[fd][p] for fd in TP for p in TP[fd]]), label=np.array([py[p] for fd in TP for p in TP[fd]]))
        import shutil
        for a in SD_ALPHAS:
            dst_ = f'{OUT}/gbm{N_}_{CTB}{aa(a)}k{K}_q{seed}{SUF}.npy'
            if not os.path.exists(dst_): shutil.copy(f'{OUT}/gbm{N_}_{CTB}k{K}_q{seed}{SUF}.npy', dst_)
        continue
    fc = f'{OUT}/set{"N" if sizes else ""}_{CT}k{K}_q{seed}{SUF}.npy'
    if os.path.exists(fc): R[name] = np.load(fc); continue
    ps = np.zeros((len(Q), NUM_CLASSES)); TSm = teacher(sizes) if SDM else None
    if PLN:   # PL=<n> (2026-11-11, user: "pseudo labels?"): transductive self-training SIMULATED on training players - for every evaluation fold the first question of up to n held-out players is added to the students' training set as a pseudo-player whose soft label is the teachers' posterior (teachers = the ordinary fold models); nothing of the real test set is involved. Caches set*_<CT>pl<n>, mask of the pseudo-labelled questions in pl<n>_mask*.npy
        assert not MT and not SD and not ORD; rpl = np.random.default_rng(4242); plmask = np.zeros(len(Q), bool)
        for fd in range(5):
            m = np.flatnonzero(qf == fd); cd_ = np.array([p for p in pls if pf[p] != fd and p in keep]); tms = [fit(cd_, 1000 * seed + 100 * fd + s + 1 + (50 if sizes else 0), sizes) for s in range(3)]; pt = predict(tms, Xt, [QI[j] for j in m])
            first = {}
            for a_, j in enumerate(m): first.setdefault(int(qp[j]), a_)
            sel = rpl.permutation(list(first.values()))[:PLN]; ids = np.array([-(int(m[a_]) + 1) for a_ in sel]); st_ = {int(p): np.eye(NUM_CLASSES)[py[p]] for p in cd_}
            for pid_, a_ in zip(ids, sel): byT[int(pid_)] = QI[m[a_]]; py[int(pid_)] = int(pt[a_].argmax()); st_[int(pid_)] = pt[a_]; plmask[m[a_]] = True
            ms = [fit(cd_, 1000 * seed + 100 * fd + s + 1 + (50 if sizes else 0), sizes, soft=st_, extra=ids) for s in range(3)]; ps[m] = predict(ms, Xt, [QI[j] for j in m])
            for pid_ in ids: del byT[int(pid_)]; del py[int(pid_)]
            print(f'  {name} pseudo-label fold {fd}: {len(ids)} pseudo-players; teachers {scores(decide(pt), qy[m]).mean():.4f} students {scores(decide(ps[m]), qy[m]).mean():.4f}  ({time.time() - t0:.0f}s)', flush=True)
        np.save(fc, ps); np.save(f'{OUT}/pl{PLN}_mask{"N" if sizes else ""}_k{K}_q{seed}{SUF}.npy', plmask); R[name] = ps; continue
    for fd in range(5):
        cd_ = np.array([p for p in pls if pf[p] != fd and p in keep]); st_ = {int(p): SDM * TSm[(int(p), fd)] + (1 - SDM) * np.eye(NUM_CLASSES)[py[p]] for p in cd_} if SDM else None
        m = np.flatnonzero(qf == fd); ms = [fit(cd_, 1000 * seed + 100 * fd + s + 1 + (50 if sizes else 0), sizes, soft=st_) for s in range(3)]; ps[m] = predict(ms, Xt, [QI[j] for j in m])
        print(f'  {name} fold {fd}: micro {scores(decide(ps[m]), qy[m]).mean():.4f}  ({time.time() - t0:.0f}s)', flush=True)
    np.save(fc, ps); R[name] = ps
if SD:
    for a in SD_ALPHAS[1:]: R[f'GBM .5 + set both .5 {aa(a)}'] = (R['GBM (sizes 1-n)'] + R['GBM (sizes 5/10/15/20)']) / 4 + (R[f'set (sizes 1-20) {aa(a)}'] + R[f'set (sizes 5/10/15/20) {aa(a)}']) / 4
    R['set (sizes 1-20)'] = R[f'set (sizes 1-20) {aa(SD_ALPHAS[0])}']; R['set (sizes 5/10/15/20)'] = R[f'set (sizes 5/10/15/20) {aa(SD_ALPHAS[0])}']
g = (R['GBM (sizes 1-n)'] + R['GBM (sizes 5/10/15/20)']) / 2; s_ = (R['set (sizes 1-20)'] + R['set (sizes 5/10/15/20)']) / 2; R['GBM both (production)'] = g; R['set both'] = s_
for w in (.25, .5, .67): R[f'GBM both x {1 - w:.2f} + set both x {w:.2f}'] = (1 - w) * g + w * s_
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, b, Z):
    o = [Z[a][ii].mean() - Z[b][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
base = 'GBM both (production)'
for k in R: print(f'{k:34s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} | ' + ' '.join(f'n{n_} {S[k][qn == n_].mean():.3f}' for n_ in SZ) + ('' if k == base else f' | - production: score {boot(k, base, S)} logloss {boot(k, base, L)}'), flush=True)
