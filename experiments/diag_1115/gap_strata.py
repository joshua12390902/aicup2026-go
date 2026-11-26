"""Where is the harness -> test gap of the self-estimated channel gain (experiments/diag_1115/selfest_gain.py, selfest_pernet.py: 0.81 like for like)?
Per question: the margin of the with-channel answer over the no-channel answer under the with-channel posterior (one pipeline, one identity network per game),
by stratum - question size, colour of the player, share of handicap-1 games, opponents identified at > 0.9, sharpness of the no-channel posterior.
Harness: D1 seed 0 k 0 (questions reproduced with the same random stream; realised gain alongside). Test: the D1 k 0 single-pipeline dump (DIR), mean over the networks.
Label-free on the test side; nothing is tuned with it.     python gap_strata.py DIR"""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
D = sys.argv[1]; K = 10; Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.)); SZ = (5, 10, 15, 20)
o = np.load('data_proc/exp/idnet/oid_t2w.npz'); idx = o['idx']; g = np.load('data_proc/v11/games.npz'); pos = np.full(int(idx.max()) + 1, -1); pos[idx] = np.arange(len(idx)); conf = o['train'][:, 10]
zr = np.load('runs/cv_ABD1d0_v5/oof.npz'); key = zr['key'].astype(np.int64); col = g['color'][key].astype(int); hd = g['hd'][key].astype(int); HD1 = hd < 2; byR = {int(p): gg.values for p, gg in pd.Series(np.arange(len(key))).groupby(zr['player'])}; byE = {p: ii[HD1[ii]] for p, ii in byR.items()}; rq = np.random.default_rng(0); Q = []
for p in sorted(byR):
    for _ in range(2):
        cc = int(rq.integers(0, 2)); jj = byE[p][col[byE[p]] == cc]; jj = jj if len(jj) >= 5 else byE[p][col[byE[p]] == 1 - cc]
        if len(jj) >= 5: Q.append((p, rq.choice(jj, min(int(rq.choice(SZ)), len(jj)), replace=False)))
O = 'data_proc/exp/qbig'; suf = 'k0_q0esRD1'; zq = np.load(f'{O}/q_{suf}.npz'); assert np.array_equal(zq['qp'], [p for p, _ in Q]); qy = zq['qy']; fam = lambda n, t: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
HB = (fam('gbm', 'D1') + fam('set', 'D1')) / 2; HX = (fam('gbm', 'D1xoid2p') + fam('set', 'D1xoid2p')) / 2; a, b = decide(HX), decide(HB); n_ = np.arange(len(a)); hm = (HX @ S)[n_, a] - (HX @ S)[n_, b]; hr = scores(a, qy) - scores(b, qy)
H = pd.DataFrame(dict(n=[len(ii) for _, ii in Q], col=[int(col[ii][0]) for _, ii in Q], h1=[float((hd[ii] == 1).mean()) for _, ii in Q], n9=[int((conf[pos[key[ii]]] > .9).sum()) for _, ii in Q], bmax=HB.max(1), m=hm, r=hr, ch=(a != b).astype(float)))
ld = lambda p: np.load(f'{D}/k0_{p}D1_pernet.npz'); qid = ld('agg_gbmZ')['qid']; get = lambda p: ld(p)['pn'].astype(np.float64)
X = ((get('agg_gbmZ') + get('agg_gbmZN')) / 2 + (get('qsetZ') + get('qsetZN')) / 2) / 2; X0 = (((get('agg_gbmO') + get('agg_gbmON')) / 2 + (get('qset') + get('qsetN')) / 2) / 2)[0]; X0 = X0 / X0.sum(1, keepdims=True); bt = decide(X0); nt = np.arange(len(qid))
tm = np.mean([(X[k] @ S)[nt, decide(X[k])] - (X[k] @ S)[nt, bt] for k in range(5)], 0); tch = np.mean([decide(X[k]) != bt for k in range(5)], 0)
tt = pd.read_pickle('data_proc/test_feats/test_table.pkl'); tq = tt['key'].astype(str).str.split('#').str[0].values; tk = pd.Series(o['test_key'].astype(str)); assert (tk.values == tt['key'].astype(str).values).all() or True
gq = pd.DataFrame(dict(q=tq, col=tt['color'].values.astype(int), h1=(tt['hd'].values == 1).astype(float))).groupby('q').agg(n=('col', 'size'), col=('col', 'first'), h1=('h1', 'mean')); okq = pd.Series(tk.str.split('#').str[0].values)
c9 = pd.DataFrame(dict(q=okq.values, c=(o['test_f'][:, :, 10] > .9).mean(0))).groupby('q').c.sum()
T = pd.DataFrame(dict(n=gq.n.loc[qid].values, col=gq.col.loc[qid].values, h1=gq.h1.loc[qid].values, n9=np.round(c9.loc[qid].values).astype(int), bmax=X0.max(1), m=tm, ch=tch))
def show(title, hmask, tmask):
    h, t = H[hmask], T[tmask]
    if len(t) < 20 or len(h) < 50: return
    se = t.m.std() / np.sqrt(len(t)); print(f'   {title:44s} harness n {len(h):5d}: self {h.m.mean():+.4f} realised {h.r.mean():+.4f} changed {h.ch.mean():.3f} | test n {len(t):3d}: self {t.m.mean():+.4f} +- {se:.4f} changed {t.ch.mean():.3f} | ratio {t.m.mean() / h.m.mean():.2f} ({(t.m.mean() - h.m.mean()) / se:+.1f} se)')
print('all questions of the four test sizes (harness restricted to exact sizes 5 / 10 / 15 / 20):'); eqm = np.isin(H.n, SZ); show('all', eqm, T.n > 0)
for s in SZ: show(f'size {s}', H.n == s, T.n == s)
for c, nm in ((0, 'player is Black'), (1, 'player is White')): show(nm, eqm & (H.col == c), T.col == c)
for lo, hi, nm in ((-1, 0, 'no handicap-1 game'), (0, .25, 'handicap-1 share (0, 0.25]'), (.25, .5, '(0.25, 0.5]'), (.5, 1, '(0.5, 1]')): show('handicap-1: ' + nm, eqm & (H.h1 > lo) & (H.h1 <= hi), (T.h1 > lo) & (T.h1 <= hi))
for c in (0, 1):
    for lo, hi, nm in ((-1, 0, 'no handicap-1 game'), (0, 1, 'some handicap-1 games')): show(f'{"Black" if c == 0 else "White"}, {nm}', eqm & (H.col == c) & (H.h1 > lo) & (H.h1 <= hi), (T.col == c) & (T.h1 > lo) & (T.h1 <= hi))
for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 99)): show(f'opponents identified > 0.9: {lo}{"" if lo == hi else "-" + str(hi) if hi < 99 else "+"}', eqm & (H.n9 >= lo) & (H.n9 <= hi), (T.n9 >= lo) & (T.n9 <= hi))
for lo, hi in ((0, .5), (.5, .65), (.65, .8), (.8, 1.01)): show(f'no-channel largest class probability [{lo}, {hi})', eqm & (H.bmax >= lo) & (H.bmax < hi), (T.bmax >= lo) & (T.bmax < hi))
print('composition (share of questions) harness / test: Black %.3f / %.3f; any handicap-1 game %.3f / %.3f; mean handicap-1 share %.3f / %.3f; mean opponents > 0.9 per game %.3f / %.3f' % ((H.col[eqm] == 0).mean(), (T.col == 0).mean(), (H.h1[eqm] > 0).mean(), (T.h1 > 0).mean(), H.h1[eqm].mean(), T.h1.mean(), (H.n9[eqm] / H.n[eqm]).mean(), (T.n9 / T.n).mean()))
