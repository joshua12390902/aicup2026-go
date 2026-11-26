"""E20 comparison (2026-11-11): question models with extra first-level evidence channels (XCH / XTAG of experiments/qset_big.py) against the same
models without, on one harness evaluation. Forms: every family alone, the d1qm form (GBM .5 + set .25 + mt0 .25) with all families replaced, and
with both versions averaged. Paired bootstrap over players; micro = all questions, eq = sizes 5/10/15/20 (with >= 200 questions) weighted equally.
  python experiments/xch_cmp.py TAGPREFIX SUFFIX XTAG [XTAG ...]     e.g.  '' k0_q0e ph ph5      or      D2 k0_q0esRD2 ph"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; tp, suf, tags = sys.argv[1], sys.argv[2], sys.argv[3:]
q = np.load(f'{O}/q_{suf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']
def fam(n, t):
    a, b = f'{O}/{n}_{t}{suf}.npy', f'{O}/{n}N_{t}{suf}.npy'; return (np.load(a) + np.load(b)) / 2 if os.path.exists(a) and os.path.exists(b) else None
G, S, M = fam('gbm', tp), fam('set', tp), fam('set', tp + 'mt0'); R = {'d1qm form (base)': .5 * G + .25 * S + .25 * M, 'GBM (base)': G, 'set (base)': S, 'mt0 (base)': M}; ref = {}
for t in tags:
    g, s, m = fam('gbm', tp + 'x' + t), fam('set', tp + 'x' + t), fam('set', tp + 'x' + t + 'mt0')
    if g is not None: R[f'GBM +{t}'] = g; ref[f'GBM +{t}'] = 'GBM (base)'
    if s is not None: R[f'set +{t}'] = s; ref[f'set +{t}'] = 'set (base)'
    if m is not None: R[f'mt0 +{t}'] = m; ref[f'mt0 +{t}'] = 'mt0 (base)'
    if g is not None and s is not None:
        R[f'GBM .5 + set .5, both +{t}'] = .5 * g + .5 * s; R['GBM .5 + set .5 (base)'] = .5 * G + .5 * S; ref[f'GBM .5 + set .5, both +{t}'] = 'GBM .5 + set .5 (base)'
    if g is not None and s is not None and m is not None:
        R[f'd1qm form, all +{t}'] = .5 * g + .25 * s + .25 * m; R[f'd1qm form, (base and +{t}) / 2'] = .25 * (G + g) + .125 * (S + s) + .125 * (M + m); R[f'GBM .25 + mt0 .75, both +{t}'] = .25 * g + .75 * m
sizes = [n for n in (5, 10, 15, 20) if (qn == n).sum() >= 200]; w = np.zeros(len(qy))
for n in sizes: w[qn == n] = 1 / (qn == n).sum() / len(sizes)
Sc = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}
pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(1000)]
def boot(a, c, Z, wt=None):
    o = [(Z[a][ii] - Z[c][ii]).mean() if wt is None else ((Z[a][ii] - Z[c][ii]) * wt[ii]).sum() / wt[ii].sum() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
print(f'{len(qy)} questions ({suf}, tag prefix "{tp}"), sizes in eq {sizes}')
for k in R:
    c = ref.get(k, 'd1qm form (base)'); print(f'{k:36s} micro {Sc[k].mean():.4f} eq {(Sc[k] * w).sum() / w.sum():.4f} logloss {L[k].mean():.4f} | ' + ' '.join(f'n{n} {Sc[k][qn == n].mean():.3f}' for n in sizes) + ('' if k.endswith('(base)') else f' | vs {c}: micro {boot(k, c, Sc)} eq {boot(k, c, Sc, w)} logloss {boot(k, c, L)}'), flush=True)
