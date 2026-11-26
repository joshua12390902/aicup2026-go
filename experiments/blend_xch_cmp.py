"""E33 (2026-11-15, review of the d1qz build): the production blend of pipeline groups WITH the opponent-identity channel, every group answering the same
single-colour questions (caches of experiments/chain_blend_xch.sh: REF C3, short questions, all four production groups; experiments/chain_blend_xch_long.sh:
REF D2, sizes 5 / 10 / 15 / 20, without F). Group posterior = the d1q form (GBM .5 + set .5, each the mean of its two size variants).
Prints the channel gain of every group by question size, then the candidate blends against the production weights (paired bootstrap over players).
  python experiments/blend_xch_cmp.py [SEED=0] [REF=C3] [XTAG=oid2p]"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0; REF = sys.argv[2] if len(sys.argv) > 2 else 'C3'; X = sys.argv[3] if len(sys.argv) > 3 else 'oid2p'; O = 'data_proc/exp/qbig'; suf = f'k0_q{seed}es' + ('' if REF == 'C3' else 'R' + REF)
q = np.load(f'{O}/q_{suf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; SZ = (5, 10, 15, 20)
TAGS = {'C3': {'D1': 'D1', 'C3': '', 'C1': 'C1own', 'F': 'Fown', 'D2': 'D2'}, 'D2': {'D2': 'D2', 'D1': 'D1own', 'C3': 'C3own', 'C1': 'C1own'}, 'D1': {'D1': 'D1', 'C3': 'C3own', 'C1': 'C1own'}}[REF]
def grp(t):
    fs = [f'{O}/{n}_{t}{suf}.npy' for n in ('gbm', 'gbmN', 'set', 'setN')]
    if not all(os.path.exists(f) for f in fs): return None
    a = [np.load(f) for f in fs]; assert all(len(x) == len(qy) for x in a); return ((a[0] + a[1]) / 2 + (a[2] + a[3]) / 2) / 2
G0 = {g: grp(t) for g, t in TAGS.items()}; GX = {g: grp(t + 'x' + X) for g, t in TAGS.items()}; have = [g for g in TAGS if G0[g] is not None and GX[g] is not None]
print(f'{REF} questions, seed {seed}: {len(qy)} questions, sizes ' + ' '.join(f'n{s} {(qn == s).sum()}' for s in SZ) + f', other {(~np.isin(qn, SZ)).sum()}; groups with both caches: {have}; missing: {[g for g in TAGS if g not in have]}')
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
sc = lambda P: scores(decide(P), qy); ll = lambda P: -np.log(P[np.arange(len(qy)), qy] + 1e-9); eq = lambda v: float(np.mean([v[qn == s].mean() for s in SZ if (qn == s).sum() >= 50]))
def ci(d, m=None):
    o = [d[ii][m[ii]].mean() if m is not None else d[ii].mean() for ii in B]; return f'{(d[m].mean() if m is not None else d.mean()):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
BK = (('5-9', (qn >= 5) & (qn <= 9)), ('10-14', (qn >= 10) & (qn <= 14)), ('15-20', qn >= 15))
print('channel gain of each group (same questions, with minus without):')
for g in have:
    d = sc(GX[g]) - sc(G0[g]); print(f'   {g:3s} level {sc(G0[g]).mean():.4f} -> {sc(GX[g]).mean():.4f} | gain {ci(d)} | ' + ' | '.join(f'{nm} games {ci(d, m)}' for nm, m in BK))
if 'D1' in have:
    for g in have:
        if g != 'D1': d = (sc(GX[g]) - sc(G0[g])) - (sc(GX['D1']) - sc(G0['D1'])); print(f'   channel gain of {g} minus that of D1: {ci(d)} | ' + ' | '.join(f'{nm} {ci(d, m)}' for nm, m in BK))
def mix(Gs, w):
    ks = [k for k in w if k in have]; assert ks; return sum(w[k] * Gs[k] for k in ks) / sum(w[k] for k in ks)
PROD = {'D1': 2, 'C3': 1, 'C1': 1, 'F': 1}
CAND = [('production weights D1:2,C3:1,C1:1,F:1', PROD), ('without C1 and F (D1:2,C3:1)', {'D1': 2, 'C3': 1}), ('C1 and F at half weight', {'D1': 2, 'C3': 1, 'C1': .5, 'F': .5}), ('without F', {'D1': 2, 'C3': 1, 'C1': 1}), ('without C1', {'D1': 2, 'C3': 1, 'F': 1}),
        ('D1 only', {'D1': 1}), ('D1:1,C3:1', {'D1': 1, 'C3': 1}), ('D2:2,D1:1,C3:1', {'D2': 2, 'D1': 1, 'C3': 1}), ('D2:2,D1:2,C3:1', {'D2': 2, 'D1': 2, 'C3': 1}), ('D2:1,D1:2,C3:1,C1:1,F:1', {'D2': 1, 'D1': 2, 'C3': 1, 'C1': 1, 'F': 1})]
for title, Gs in (('WITH the channel', GX), ('WITHOUT the channel', G0)):
    base = mix(Gs, PROD); sb, lb = sc(base), ll(base); print(f'blends {title} (groups absent from this evaluation are left out of every blend: {[g for g in PROD if g not in have]}); differences against the production weights:')
    for nm, w in CAND:
        if not all(k in have or k in ('F',) and REF != 'C3' for k in w) and any(k not in have for k in w if k != 'F'): continue
        P = mix(Gs, w); s = sc(P); d = s - sb
        print(f'   {nm:38s} micro {s.mean():.4f} eq {eq(s):.4f} logloss {ll(P).mean():.4f} | diff {ci(d)} | eq diff {eq(d):+.4f} | logloss diff {ci(ll(P) - lb)} | ' + ' '.join(f'{b_} {ci(d, m)}' for b_, m in BK))
d = sc(mix(GX, PROD)) - sc(mix(G0, PROD)); print(f'channel gain of the production blend: {ci(d)} (eq {eq(d):+.4f}) | ' + ' | '.join(f'{nm} {ci(d, m)}' for nm, m in BK))
