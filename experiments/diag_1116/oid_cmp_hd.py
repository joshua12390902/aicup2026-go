"""Paired comparison of two channel versions (as experiments/oid_cmp.py, d1q form) BY THE HANDICAP-1 SHARE of the question (2026-11-16; a side print promised
in the pre-registration of the role-matched profiles, for information only - never an adoption condition). The evaluation questions of experiments/qset_big.py
(mode 'es': one colour per question, games with handicap <= 1) are rebuilt with the same random stream and verified against the cached q_*.npz (players and sizes).
  python experiments/diag_1116/oid_cmp_hd.py NEW OLD        (XTAGs, e.g. oid_t25nbr oid_t25nbp; OLD = '-' compares with no channel)"""
import os, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; new, old = sys.argv[1], sys.argv[2]; g = np.load('data_proc/v11/games.npz'); SZ = [5, 10, 15, 20]
fam = lambda n, t, suf: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
def hd1_share(ref, seed, K):   # the question construction of qset_big.py (TAG = REF, mode 'es')
    zr = np.load(f'runs/cv_AB{ref}d{K}_v5/oof.npz'); key = zr['key'].astype(np.int64); hd = g['hd'][key]; col = g['color'][key].astype(int)
    by = {int(p): s.values for p, s in pd.Series(np.arange(len(key))).groupby(zr['player'])}; rq = np.random.default_rng(seed); out = []
    for p in sorted(by):
        ii = by[p]; ii = ii[hd[ii] < 2]
        for _ in range(2):
            c = int(rq.integers(0, 2)); jj = ii[col[ii] == c]; jj = jj if len(jj) >= 5 else ii[col[ii] == 1 - c]
            if len(jj) >= 5: q = rq.choice(jj, min(int(rq.choice(SZ)), len(jj)), replace=False); out.append((p, len(q), (hd[q] == 1).mean()))
    return np.array(out)
D = []
for tp, seed, K in (('D2', 0, 0), ('D1', 0, 0), ('D2', 1, 1)):
    suf = f'k{K}_q{seed}esR{tp}'; q = np.load(f'{O}/q_{suf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; H = hd1_share(tp, seed, K); assert len(H) == len(qp) and (H[:, 0] == qp).all() and (H[:, 1] == qn).all(), f'{suf}: the rebuilt questions differ from the cached ones'
    tb = tp if old == '-' else tp + 'x' + old; pb = (fam('gbm', tb, suf) + fam('set', tb, suf)) / 2; px = (fam('gbm', tp + 'x' + new, suf) + fam('set', tp + 'x' + new, suf)) / 2; ar = np.arange(len(qy))
    D.append(dict(qp=qp, h=H[:, 2], d=scores(decide(px), qy) - scores(decide(pb), qy), ll=-np.log(px[ar, qy] + 1e-9) + np.log(pb[ar, qy] + 1e-9), idx={p: np.flatnonzero(qp == p) for p in np.unique(qp)}))
players = np.unique(np.concatenate([d['qp'] for d in D])); r = np.random.default_rng(0); BS = [r.choice(players, len(players)) for _ in range(500)]
def pooled(key, m, ps=None):
    v = []
    for d in D:
        ii = np.arange(len(d['qp'])) if ps is None else np.concatenate([d['idx'][p] for p in ps if p in d['idx']]); ii = ii[m(d)[ii]]; v.append(d[key][ii].mean() if len(ii) else np.nan)
    return np.nanmean(v)
print(f'channel "{new}" against {"no channel" if old == "-" else "channel " + chr(34) + old + chr(34)}: d1q form by the handicap-1 share of the question, pooled over 3 evaluations (bootstrap over players)')
for name, m in (('no handicap-1 game', lambda d: d['h'] == 0), ('share in (0, 0.3]', lambda d: (d['h'] > 0) & (d['h'] <= .3)), ('share > 0.3', lambda d: d['h'] > .3), ('all questions', lambda d: d['h'] >= 0)):
    n = sum(int(m(d).sum()) for d in D); a = [pooled('d', m, ps) for ps in BS]; b = [pooled('ll', m, ps) for ps in BS]
    print(f'   {name:20s} {n:6d} questions ({n / sum(len(d["qp"]) for d in D):.3f}): micro {pooled("d", m):+.4f} [{np.percentile(a, 2.5):+.4f}, {np.percentile(a, 97.5):+.4f}]  logloss {pooled("ll", m):+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]')
