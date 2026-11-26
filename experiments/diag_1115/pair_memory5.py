"""Pair memory of a candidate identity model that exists for ONE game fold only (pilot stage), as a difference against a reference model on the same design
(the single-fold companion of pair_memory4.py; 2026-11-15 night; standard errors and null corrected after the review of 2026-11-16).
G = a game of fold F stored under p whose opponent the CANDIDATE file identifies as o at >= THR. B = a game stored under o whose opponent the 5-fold LINK file
identifies as p at >= 0.5 (any fold). The candidate model of fold F was trained on B's target side unless B is in fold F. Statistic: the share of the (G, B)
combinations with B in fold F. Without any memory it equals the share of the link-identified games that lie in fold F (printed as "null"; close to 0.200 but not
exactly: the link models of the five folds identify slightly different numbers of games). The link file's own memory lowers the share a little for every
candidate alike, so the number to read is the DIFFERENCE between the candidate and the reference file (the same statistic with G selected by the reference).
Standard errors: bootstrap over unordered PAIRS of players (several G of one pair share their partner counts; a row bootstrap is 1.6-1.8 times too narrow), with
the SAME pair weights for candidate and reference in the difference. Power is low: the smallest detectable difference is about 0.007-0.009 (roughly a doubling of
the opening networks' pair memory); the binding check is pair_memory4.py on the 5-fold file.
  python pair_memory5.py LINKFILE CANDFILE[:NAME] REFFILE[:NAME] [FOLD=0]"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); g = np.load('data_proc/v11/games.npz'); PL = g['player'].astype(np.int64); rng = np.random.default_rng(1); F = int(sys.argv[4]) if len(sys.argv) > 4 else 0
L = np.load(sys.argv[1]); idx = L['idx'].astype(np.int64); pl = PL[idx]; NPL = len(L['plab']); gf = (idx * 2654435761 % 1000003) % 5; okL = (L['train'][:, :10].sum(1) > .5) & (L['topp'][:, 0] >= .5); tL = L['topi'][:, 0].astype(np.int64)
key = pl[okL] * NPL + tL[okL]; u, inv = np.unique(key, return_inverse=True); nall = np.bincount(inv, minlength=len(u)).astype(float); nF = np.bincount(inv, weights=(gf[okL] == F).astype(float), minlength=len(u)); NULL = float((gf[okL] == F).mean())
def sums(f, thr):   # per G with a partner: (unordered pair id, partner games in all folds, partner games in fold F)
    o = np.load(f); assert (o['idx'].astype(np.int64) == idx).all(); m = (gf == F) & (o['train'][:, :10].sum(1) > .5) & (o['topp'][:, 0] >= thr); p = pl[m]; q = o['topi'][m, 0].astype(np.int64); k = q * NPL + p
    pos = np.minimum(np.searchsorted(u, k), len(u) - 1); hit = u[pos] == k; return np.minimum(p, q)[hit] * NPL + np.maximum(p, q)[hit], nall[pos][hit], nF[pos][hit], int(m.sum())
specs = [(s.split(':') + [os.path.basename(s)])[:2] for s in sys.argv[2:4]]; print(f'link {os.path.basename(sys.argv[1])}: {int(okL.sum())} games identified at >= 0.5; null (share of them in fold {F}) {NULL:.4f}')
for thr in (.5, .9):
    S = [sums(f, thr) for f, _ in specs]; cl, ci = np.unique(np.concatenate([s_[0] for s_ in S]), return_inverse=True); n0 = len(S[0][0]); A = []; B = []
    for j, s_ in enumerate(S): c_ = ci[:n0] if j == 0 else ci[n0:]; A.append(np.bincount(c_, weights=s_[1], minlength=len(cl))); B.append(np.bincount(c_, weights=s_[2], minlength=len(cl)))
    W = rng.poisson(1., (400, len(cl))).astype(float); r = [(W @ B[j]) / (W @ A[j]) for j in range(2)]; top = [float((A[j] / A[j].sum()).max()) for j in range(2)]
    for j, (f, name) in enumerate(specs): print(f'   {name:10s} >= {thr}: {S[j][3]} games of fold {F} identified, {len(S[j][0])} with a partner game | share of the partner games in fold {F}: {B[j].sum() / A[j].sum():.4f} +- {r[j].std():.4f} (pair bootstrap; null {NULL:.4f}); largest single pair carries {top[j]:.3f} of the weight')
    d = B[0].sum() / A[0].sum() - B[1].sum() / A[1].sum(); print(f'   {specs[0][1]} minus {specs[1][1]} at >= {thr}: {d:+.4f} +- {(r[0] - r[1]).std():.4f} (paired pair bootstrap; z {d / (r[0] - r[1]).std():+.1f})   negative = more pair memory than the reference')
