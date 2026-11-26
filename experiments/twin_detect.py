"""Stronger same-player detector for pairs of questions (PLAN 2026-11-07): are any two of the 800 test questions the same player?
A question = its games' per-game feature vectors (the 469 KataGo-derived columns shared by the training tables and the test table) plus the
opening-fingerprint bag of experiments/overlap_check.py. Pair features = |mean z-scored vector of A - of B|, sizes, fingerprint cosine, same
colour. LightGBM on pseudo-question pairs of training players (twins = two disjoint same-player questions; negatives = different players, half
of them with the same label), held-out players for the operating points. Then every pair of test questions is scored.
  AICUP_PROC=data_proc/v11 python experiments/twin_detect.py [--neg 1500000] [--out data_proc/exp/twin]
Label-free on the test side; the rank predictions of a pair are only used afterwards as a consistency check (twins must share the rank)."""
import os, sys, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, scipy.sparse as sp, lightgbm as lgb
from common import parse_moves, parse_handicap
ap = argparse.ArgumentParser(); ap.add_argument('--neg', type=int, default=1500000); ap.add_argument('--pos-per-player', type=int, default=3); ap.add_argument('--out', default='data_proc/exp/twin'); ap.add_argument('--threads', type=int, default=12); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); t0 = time.time(); rng = np.random.default_rng(0)
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'overlap_check.py')).read()
exec(src[src.index('K = 20'):src.index('g = np.load')]); exec(src[src.index('def bag('):src.index('rng = np.random')])
root = os.environ.get('AICUP_PROC', 'data_proc/v11'); g = np.load(os.path.join(root, 'games.npz')); mv = np.load(os.path.join(root, 'moves.npy'), mmap_mode='r')
# ---- training games: all analysed tables (up to 40 games per player)
T = pd.concat([pd.read_pickle(f'data_proc/kata_games{k}.pkl') for k in ('A', 'B_val', 'B_tr', 'C1', 'C2', 'C3', 'D1', 'D2')], ignore_index=True)
TT = pd.read_pickle('data_proc/test_feats/test_table.pkl'); TT2 = pd.read_pickle('data_proc/test_feats2/test_table.pkl')
cols = [c for c in T.columns if c in TT.columns and c not in ('key', 'label', 'player')]; print(f'{len(T)} training games, {T.player.nunique()} players, {len(cols)} feature columns', flush=True)
X = T[cols].to_numpy(np.float32); mu = np.nanmean(X, 0); sd = np.nanstd(X, 0) + 1e-6; Z = np.nan_to_num((X - mu) / sd)
key = T['key'].to_numpy(np.int64); color = T['color'].to_numpy(np.int64); player = T['player'].to_numpy(); label = T['label'].to_numpy()
# fingerprints of the training games (first K plies from the packed store)
ptr, n_moves = g['move_ptr'], g['n_moves']; ar = np.arange(K); M = np.asarray(mv[np.minimum(ptr[key, None] + ar, len(mv) - 1)]).astype(np.int64); M[ar[None] >= n_moves[key][:, None]] = -1
TOK = tokens(M, color); pid, pinv = np.unique(player, return_inverse=True); P = len(pid)
df_all = np.asarray((bag(pinv, TOK, P) > 0).sum(0)).ravel(); idf = np.log((1 + P) / (1 + df_all)) + 1
# ---- pseudo-questions: same colour within a question (like the test), sizes 5/10/15/20
byPC = pd.Series(np.arange(len(T))).groupby([pinv, color]).apply(lambda s: s.values); SIZES = np.array([5, 10, 15, 20])
Q = []  # (player index, colour, rows)
for (p, c), ii in byPC.items():
    ii = rng.permutation(ii); used = 0
    while len(ii) - used >= 5:
        n = int(rng.choice(SIZES[SIZES <= len(ii) - used])); Q.append((p, c, ii[used:used + n])); used += n
qp = np.array([q[0] for q in Q]); qc = np.array([q[1] for q in Q]); qn = np.array([len(q[2]) for q in Q]); qrows = [q[2] for q in Q]
QZ = np.stack([Z[r].mean(0) for r in qrows]); QB = norm(bag(np.concatenate([np.full(len(r), i) for i, r in enumerate(qrows)]), TOK[np.concatenate(qrows)], len(Q)), idf)
qlab = label[[r[0] for r in qrows]]; print(f'{len(Q)} pseudo-questions from {len(np.unique(qp))} players ({time.time() - t0:.0f}s)', flush=True)
hold = rng.random(P) < 0.2  # held-out players
def pair_feats(i, j, QZ1=QZ, QZ2=QZ, QB1=QB, QB2=QB, qn1=qn, qn2=qn, qc1=qc, qc2=qc):
    d = np.abs(QZ1[i] - QZ2[j]); s = np.asarray(QB1[i].multiply(QB2[j]).sum(1)).ravel()
    return np.column_stack([d, np.minimum(qn1[i], qn2[j]), np.maximum(qn1[i], qn2[j]), s, (qc1[i] == qc2[j]).astype(np.float32)]).astype(np.float32)
# positives: pairs of questions of the same player (any colours)
byp = pd.Series(np.arange(len(Q))).groupby(qp).apply(lambda s: s.values); pos = []
for p, qq in byp.items():
    if len(qq) < 2: continue
    for _ in range(a.pos_per_player):
        i, j = rng.choice(qq, 2, replace=False); pos.append((i, j))
pos = np.array(pos); ri = rng.integers(0, len(Q), a.neg); rj = rng.integers(0, len(Q), a.neg)
# half of the negatives: same label (the hard case)
bylab = pd.Series(np.arange(len(Q))).groupby(qlab).apply(lambda s: s.values); half = a.neg // 2
lab_i = qlab[ri[:half]]; rjh = np.empty(half, np.int64)
for l in np.unique(lab_i): m_ = lab_i == l; rjh[m_] = rng.choice(bylab[l], int(m_.sum()))
rj[:half] = rjh
neg = np.column_stack([ri, rj]); neg = neg[qp[neg[:, 0]] != qp[neg[:, 1]]]
pairs = np.concatenate([pos, neg]); y = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))]).astype(np.float32)
te = hold[qp[pairs[:, 0]]] | hold[qp[pairs[:, 1]]]  # a pair touching a held-out player is held out
print(f'{len(pos)} positive pairs, {len(neg)} negative pairs (half same label); held out {int(te.sum())} ({time.time() - t0:.0f}s)', flush=True)
F = np.concatenate([pair_feats(pairs[k:k + 200000, 0], pairs[k:k + 200000, 1]) for k in range(0, len(pairs), 200000)])
names = [f'd_{c}' for c in cols] + ['n_min', 'n_max', 'fp_cos', 'same_colour']
params = dict(objective='binary', learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, num_threads=a.threads, verbose=-1, scale_pos_weight=1.0)
ds = lgb.Dataset(F[~te], y[~te], feature_name=names); dv = lgb.Dataset(F[te], y[te], reference=ds)
m = lgb.train(params, ds, 2000, valid_sets=[dv], callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)]); m.save_model(os.path.join(a.out, 'pair_model.txt'))
s = m.predict(F[te]); yt = y[te]; from sklearn.metrics import roc_auc_score; print(f'held-out AUC {roc_auc_score(yt, s):.4f}, best iteration {m.best_iteration} ({time.time() - t0:.0f}s)', flush=True)
negs = np.sort(s[yt == 0]); poss = s[yt == 1]; nmin = np.minimum(qn[pairs[te][:, 0]], qn[pairs[te][:, 1]]); pn = nmin[yt == 1]
print('operating points (held-out players): false-positive rate -> threshold, detection rate of twins overall and by the smaller question size')
OPS = {}
for fpr in (1e-2, 1e-3, 1e-4, 1e-5, 2e-6):
    k = int(len(negs) * (1 - fpr)); thr = negs[min(k, len(negs) - 1)]; OPS[fpr] = thr
    print(f'  FPR {fpr:.0e}: thr {thr:.4f}  twins detected {(poss > thr).mean():.3f}  by n_min ' + ' '.join(f'{n}:{(poss[pn == n] > thr).mean():.2f}' for n in SIZES))
imp = m.feature_importance('gain'); o = np.argsort(-imp)[:12]; print('top features:', [(names[i], round(imp[i] / imp.sum(), 3)) for i in o])
# ---- a null directly comparable with the test: 800 pseudo-questions of distinct held-out players (200 per size), all 319,600 pairs scored;
# and the same with 100 twins injected (100 of the 800 replaced by a second question of another one's player)
hq = np.flatnonzero(hold[qp]); print('\nnull with the test layout (held-out players; 3 draws each): pairs above the thresholds, no twins | 100 twin pairs injected')
for rep in range(3):
    pick = []
    for n in SIZES:
        cand = hq[qn[hq] == n]; cp = qp[cand]; _, first = np.unique(cp, return_index=True); c2 = rng.permutation(cand[first]); pick.append(c2[:200])
    pick = np.concatenate(pick); pp = qp[pick]; _, keep = np.unique(pp, return_index=True); pick = pick[np.sort(keep)][:800]
    res = []
    for inject in (0, 100):
        sel = pick.copy()
        if inject:
            donors = rng.choice(len(sel), inject * 2, replace=False); src_, dst = donors[:inject], donors[inject:]
            for s_, d_ in zip(src_, dst):
                qq = byp.get(qp[sel[s_]], np.array([])); alt = qq[qq != sel[s_]]
                if len(alt): sel[d_] = rng.choice(alt)
        i1, j1 = np.triu_indices(len(sel), 1); sc = m.predict(np.concatenate([pair_feats(sel[i1[k:k + 200000]], sel[j1[k:k + 200000]]) for k in range(0, len(i1), 200000)]))
        res.append([int((sc > thr).sum()) for thr in OPS.values()])
    print(f'  draw {rep}: ' + ' | '.join(' '.join(f'{v:5d}' for v in r) for r in res) + '   (thresholds FPR ' + ' '.join(f'{f:.0e}' for f in OPS) + ')')
# ---- the test questions
tests = pd.concat([pd.read_csv(f'tests/rank_prediction_test_{k}.csv') for k in ('public', 'private')]).reset_index(drop=True); qid = tests['question_id'].values
tm, tc, tq = [], [], []
for qi, r in tests.iterrows():
    for k in range(1, int(r['num_games']) + 1):
        s_ = r[f'sgf_{k}']
        if parse_handicap(s_) >= 2: continue
        mm = parse_moves(s_)[:K].astype(np.int64); mm = np.concatenate([mm, -np.ones(K - len(mm), np.int64)]); tm.append(mm); tc.append(1 if str(r[f'color_{k}']).strip().upper().startswith('W') else 0); tq.append(qi)
TKT = tokens(np.stack(tm), np.array(tc)); tq = np.array(tq); TB = norm(bag(tq, TKT, len(tests)), idf)
def test_Z(tab):
    q = tab['key'].str.split('#').str[0].map({q: i for i, q in enumerate(qid)}).to_numpy(); Xt = tab[cols].to_numpy(np.float32); Zt = np.nan_to_num((Xt - mu) / sd)
    return np.stack([Zt[q == i].mean(0) for i in range(len(qid))]), np.array([(q == i).sum() for i in range(len(qid))]), np.array([tab['color'].to_numpy()[q == i][0] for i in range(len(qid))])
TZ, tn, tcol = test_Z(TT); TZ2, _, _ = test_Z(TT2)
ii, jj = np.triu_indices(len(qid), 1); FT = np.concatenate([pair_feats(ii[k:k + 200000], jj[k:k + 200000], TZ, TZ, TB, TB, tn, tn, tcol, tcol) for k in range(0, len(ii), 200000)]); st = m.predict(FT)
FT2 = np.concatenate([pair_feats(ii[k:k + 200000], jj[k:k + 200000], TZ2, TZ2, TB, TB, tn, tn, tcol, tcol) for k in range(0, len(ii), 200000)]); st2 = m.predict(FT2); sm = (st + st2) / 2
split = np.array([q.startswith('pub_') for q in qid]); print(f'\nTEST: {len(ii)} pairs of questions (extraction 1 / extraction 2 / mean of both)')
for fpr, thr in OPS.items():
    exp = fpr * len(ii); print(f'  FPR {fpr:.0e} (thr {thr:.4f}; false pairs expected {exp:.1f}): pairs above {int((st > thr).sum())} / {int((st2 > thr).sum())} / {int((sm > thr).sum())}; of the mean-scored: within a split {int(((sm > thr) & (split[ii] == split[jj])).sum())}, across {int(((sm > thr) & (split[ii] != split[jj])).sum())}')
o = np.argsort(-sm)[:25]; sub = pd.read_csv('submission_d1q.csv').set_index('question_id')['pred_rank'] if os.path.exists('submission_d1q.csv') else None
print('  top 25 pairs (mean score; the two questions\' sizes, colours, and our predicted ranks for the consistency check):')
for k in o: print(f'    {qid[ii[k]]} {qid[jj[k]]}  score {sm[k]:.4f}  n {tn[ii[k]]}/{tn[jj[k]]}  colour {"BW"[tcol[ii[k]]]}/{"BW"[tcol[jj[k]]]}' + (f'  pred {sub[qid[ii[k]]]}/{sub[qid[jj[k]]]}' if sub is not None else ''))
if sub is not None:
    pr = sub.loc[qid].values; agree = pr[ii] == pr[jj]
    for fpr, thr in OPS.items():
        sel = sm > thr
        if sel.sum(): print(f'  predicted ranks agree: pairs above FPR {fpr:.0e} threshold {agree[sel].mean():.3f} (n={int(sel.sum())}) vs all pairs {agree.mean():.3f}')
np.savez(os.path.join(a.out, 'test_pairs.npz'), i=ii, j=jj, s1=st, s2=st2, qid=qid, ops=np.array(list(OPS.items())))
print(f'done ({time.time() - t0:.0f}s)')
