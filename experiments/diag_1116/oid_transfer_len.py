"""Review 2026-11-16 (lens: harness vs test validity of the m2 board-aware identity network). Label-free train/test comparison of opponent-identity files
(experiments/idnet_nbfuse.py / idnet_feats.py outputs; per-fold *_f<k>.npz or 5-fold files). CPU only, reads only the given files, games.npz and the test CSVs.
For every file: the share of OPPONENT sides whose largest player posterior exceeds .5 / .9 (and the mean largest posterior),
  training opponent sides (scored by the model of the game's own fold; per-fold file: that fold's games only), REWEIGHTED to the test's joint
  handicap x colour x game-length mix (cells hd {0,1} x colour of the storing / test player x length bin), against
  test opponent sides (per-fold file: that fold's model; 5-fold file: the mean over the per-fold models' shares, test_f),
overall, per game-length bin (training reweighted to the test's handicap x colour mix within the bin) and per handicap x colour cell.
Ratio = test / training. With several files, the FIRST is the reference: increment ratio = (test_B - test_A) / (train_B - train_A), paired bootstrap.
Bootstrap: Poisson weights over test QUESTIONS and over training STORING PLAYERS (both sides of the ratio vary), 400 draws, 95% percentile intervals.
  python -I oid_transfer_len.py REF[:NAME] FILE[:NAME] [FILE[:NAME] ...]   (all files must cover the same folds)
What to read: a total ratio well below 1 is expected (the test opponent is in the labelled set 83-87% of the time; the training opponent's closure is unknown)
- compare a candidate's ratios with the reference's; an increment ratio clearly below the reference's total ratio, or one that falls with game length while
the reference's does not, means the candidate's additional identifications are partly harness-only."""
import os, sys, re
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, f'{R}/src')
from common import parse_moves, parse_handicap
B_ = 400; rng = np.random.default_rng(0); LB = [40, 160, 200, 240, 280, 10 ** 6]; LBN = ['<160', '160-199', '200-239', '240-279', '280+']; CN = ['HD0-B', 'HD0-W', 'HD1-B', 'HD1-W']   # every game has >= 100 moves; CN = ['HD0-B', 'HD0-W', 'HD1-B', 'HD1-W']
g = np.load(f'{R}/data_proc/v11/games.npz'); HD = g['hd'].astype(np.int64); NMV = g['n_moves'].astype(np.int64); COL = g['color'].astype(np.int64); PLY = g['player'].astype(np.int64)
rows = {}
for f in ('public', 'private'):
    df = pd.read_csv(f'{R}/tests/rank_prediction_test_{f}.csv')
    for _, q in df.iterrows():
        c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1
        for k in range(1, int(q['num_games']) + 1): s = q[f'sgf_{k}']; rows[f'{q["question_id"]}#{k}'] = (len(parse_moves(s)), parse_handicap(s), c, q['question_id'])
specs = [(s.split(':') + [os.path.basename(s)])[:2] for s in sys.argv[1:]]; F = []
for f, name in specs:
    o = np.load(f); idx = o['idx'].astype(np.int64); tr = o['train']; ok = tr[:, :10].sum(1) > .5; tf = o['test_f'] if 'test_f' in o.files else o['test'][None]; tkey = o['test_key'].astype(str)
    F.append(dict(name=name, idx=idx, ok=ok, pm=tr[:, 10].astype(np.float64), tpm=tf[:, :, 10].astype(np.float64), tkey=tkey, folds=np.unique(o['fold'][ok]) if 'fold' in o.files else None))
idx = F[0]['idx']; ok = F[0]['ok']; tkey = F[0]['tkey']
for d in F: assert (d['idx'] == idx).all() and (d['ok'] == ok).all() and (d['tkey'] == tkey).all(), f'{d["name"]}: rows / folds / test keys differ from the reference'
# covariates
r_ = np.flatnonzero(ok); hd = HD[idx][r_]; col = COL[idx][r_]; ln = NMV[idx][r_]; lb = np.searchsorted(LB, ln, side='right') - 1; cell = hd * 2 + col; sp = PLY[idx][r_]
th = np.array([rows[k][1] for k in tkey]); tc = np.array([rows[k][2] for k in tkey]); tl = np.array([rows[k][0] for k in tkey]); tlb = np.searchsorted(LB, tl, side='right') - 1; tcell = th * 2 + tc
qid = np.array([rows[k][3] for k in tkey]); qu, qi = np.unique(qid, return_inverse=True); pu, pi = np.unique(sp, return_inverse=True)
assert th.max() <= 1 and (tl >= 40).all()
J = cell * len(LBN) + lb; Jt = tcell * len(LBN) + tlb; NJ = 4 * len(LBN); ptr = np.bincount(J, minlength=NJ) / len(J); pte = np.bincount(Jt, minlength=NJ) / len(Jt)
assert (ptr[pte > 0] > 0).all(), 'a test cell without training games'
print(f'training opponent sides {len(r_)} ({len(pu)} storing players), test games {len(tkey)} ({len(qu)} questions); folds {F[0]["folds"]}')
print('length bins ' + ' / '.join(LBN) + ': training ' + ' / '.join(f'{v:.3f}' for v in np.bincount(lb, minlength=5) / len(lb)) + ' | test ' + ' / '.join(f'{v:.3f}' for v in np.bincount(tlb, minlength=5) / len(tlb)))
def wshare(x, w, grp, ng, wb):   # weighted mean of x with weights w, cluster bootstrap weights wb [B, ng] -> (point, [B])
    sx = np.bincount(grp, weights=w * x, minlength=ng); sw = np.bincount(grp, weights=w, minlength=ng); return sx.sum() / sw.sum(), (wb @ sx) / (wb @ sw)
WP = rng.poisson(1., (B_, len(pu))).astype(np.float64); WQ = rng.poisson(1., (B_, len(qu))).astype(np.float64)
def stats(d, sel_tr, sel_te, wtr):   # -> dict stat -> (train, test, train_bs, test_bs)
    out = {}
    for nm, ftr, fte in (('>.5', d['pm'][r_] > .5, (d['tpm'] > .5).mean(0)), ('>.9', d['pm'][r_] > .9, (d['tpm'] > .9).mean(0)), ('mean', d['pm'][r_], d['tpm'].mean(0))):
        a, abs_ = wshare(ftr.astype(float)[sel_tr], wtr[sel_tr], pi[sel_tr], len(pu), WP); b, bbs = wshare(fte.astype(float)[sel_te], np.ones(int(sel_te.sum())), qi[sel_te], len(qu), WQ); out[nm] = (a, b, abs_, bbs)
    return out
def ci(v): return f'[{np.nanpercentile(v, 2.5):.3f}, {np.nanpercentile(v, 97.5):.3f}]'
groups = [('ALL (test hd x colour x length mix)', np.ones(len(r_), bool), np.ones(len(tkey), bool), (pte / np.maximum(ptr, 1e-12))[J])]
for b in range(len(LBN)):   # within a length bin: reweight to the test's hd x colour mix of that bin
    mtr = lb == b; mte = tlb == b; pc_t = np.bincount(tcell[mte], minlength=4) / max(mte.sum(), 1); pc = np.bincount(cell[mtr], minlength=4) / max(mtr.sum(), 1); groups.append((f'length {LBN[b]:8s} (test n={int(mte.sum())})', mtr, mte, (pc_t / np.maximum(pc, 1e-12))[cell]))
for c_ in range(4):
    mtr = cell == c_; mte = tcell == c_; pl_t = np.bincount(tlb[mte], minlength=5) / max(mte.sum(), 1); pl_ = np.bincount(lb[mtr], minlength=5) / max(mtr.sum(), 1); groups.append((f'cell {CN[c_]}   (test n={int(mte.sum())})', mtr, mte, (pl_t / np.maximum(pl_, 1e-12))[lb]))
for gname, mtr, mte, w in groups:
    if mte.sum() < 30 or mtr.sum() < 300: print(f'\n== {gname}: skipped (too few games)'); continue
    print(f'\n== {gname}')
    S = [stats(d, mtr, mte, w) for d in F]
    for nm in ('>.5', '>.9', 'mean'):
        line = f'   {nm:5s}'
        for d, s in zip(F, S):
            a, b, abs_, bbs = s[nm]; line += f' | {d["name"]}: train {a:.4f} test {b:.4f} ratio {b / a:.3f} {ci(bbs / abs_)}'
        print(line)
        for d, s in zip(F[1:], S[1:]):
            a0, b0, a0s, b0s = S[0][nm]; a, b, abs_, bbs = s[nm]; inc = (b - b0) / (a - a0) if abs(a - a0) > 1e-9 else np.nan; incs = (bbs - b0s) / (abs_ - a0s)
            print(f'         increment {F[0]["name"]} -> {d["name"]}: train {a - a0:+.4f} test {b - b0:+.4f} increment ratio {inc:.3f} {ci(incs)}')
