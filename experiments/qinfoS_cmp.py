"""E26 (2026-11-11): info features (E25) + single-colour training questions (E19). d1q form (GBM .5 + set .5) on single-colour evaluation questions.
Versions of the question models: base (no info, mixed-colour training = production), info (E25), info + single-colour training, S-mix = mean of both trainings.
Pre-registered (PLAN 2026-11-11 21:00): form "info, S-mix" against "base, mixed"; discovery D2 es seed 0 / pipeline 0; confirmation = D2 es seed 1 / pipeline 1 and
D1 es POOLED (mean of the two differences, joint bootstrap over players); criterion: pooled micro and eq >= +0.003 with intervals excluding 0.
  python experiments/qinfoS_cmp.py [XTAG=pq]"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; xt = sys.argv[1] if len(sys.argv) > 1 else 'pq'
EV = {'discovery: D2 es s0k0': ('D2', 'k0_q0es', 'RD2'), 'confirmation: D2 es s1k1': ('D2', 'k1_q1es', 'RD2'), 'confirmation: D1 es s0k0': ('D1', 'k0_q0es', 'RD1')}
def fam(n, t, suf):
    a, b = f'{O}/{n}_{t}{suf}.npy', f'{O}/{n}N_{t}{suf}.npy'; return (np.load(a) + np.load(b)) / 2 if os.path.exists(a) and os.path.exists(b) else None
D = {}
for name, (tp, s0, ref) in EV.items():
    q = np.load(f'{O}/q_{s0}{ref}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; V = {}
    for vn, t, suf in (('base, mixed', tp, s0 + ref), ('base, single', tp, s0 + 'S' + ref), ('info, mixed', tp + 'x' + xt, s0 + ref), ('info, single', tp + 'x' + xt, s0 + 'S' + ref)):
        g, s = fam('gbm', t, suf), fam('set', t, suf); V[vn] = None if g is None or s is None else .5 * g + .5 * s
    if any(v is None for v in V.values()): print(f'{name}: caches missing ({[k for k, v in V.items() if v is None]}), skipped'); continue
    V['base, S-mix'] = (V['base, mixed'] + V['base, single']) / 2; V['info, S-mix'] = (V['info, mixed'] + V['info, single']) / 2
    sizes = [n for n in (5, 10, 15, 20) if (qn == n).sum() >= 200]; we = np.zeros(len(qy))
    for n in sizes: we[qn == n] = 1 / (qn == n).sum() / len(sizes)
    D[name] = dict(qp=qp, qn=qn, we=we, wm=np.ones(len(qy)) / len(qy), idx={p: np.flatnonzero(qp == p) for p in np.unique(qp)}, sc={k: scores(decide(v), qy) for k, v in V.items()}, ll={k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in V.items()})
players = np.unique(np.concatenate([d['qp'] for d in D.values()])); r = np.random.default_rng(0); BS = [r.choice(players, len(players)) for _ in range(1000)]
def stat(d, x, wt, ps=None):
    ii = np.arange(len(d['qp'])) if ps is None else np.concatenate([d['idx'][p] for p in ps if p in d['idx']]); return (x[ii] * d[wt][ii]).sum() / d[wt][ii].sum()
ci = lambda o: f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
PAIRS = (('info, S-mix', 'base, mixed'), ('info, S-mix', 'info, mixed'), ('info, mixed', 'base, mixed'), ('base, S-mix', 'base, mixed'), ('info, single', 'base, mixed'))
for name, d in D.items():
    print(f'== {name}: {len(d["qp"])} questions, sizes ' + ' '.join(f'n{n}:{int((d["qn"] == n).sum())}' for n in (5, 10, 15, 20)))
    for k in d['sc']: print(f'  {k:14s} micro {d["sc"][k].mean():.4f} eq {stat(d, d["sc"][k], "we"):.4f} logloss {d["ll"][k].mean():.4f} | ' + ' '.join(f'n{n} {d["sc"][k][d["qn"] == n].mean():.3f}' for n in (5, 10, 15, 20)))
    for a, c in PAIRS: print(f'  {a:13s} vs {c:12s}: micro {ci([stat(d, d["sc"][a] - d["sc"][c], "wm", ps) for ps in BS])} eq {ci([stat(d, d["sc"][a] - d["sc"][c], "we", ps) for ps in BS])} logloss {ci([stat(d, d["ll"][a] - d["ll"][c], "wm", ps) for ps in BS])}', flush=True)
for title, sel in (('POOLED over the confirmation evaluations (pre-registered criterion)', [d for n, d in D.items() if n.startswith('confirmation')]), ('POOLED over all evaluations (discovery included, for reference)', list(D.values()))):
    if len(sel) >= 2:
        print(f'== {title}: {len(sel)} evaluations')
        for a, c in PAIRS: print(f'  {a:13s} vs {c:12s}: micro {ci([np.mean([stat(d, d["sc"][a] - d["sc"][c], "wm", ps) for d in sel]) for ps in BS])} eq {ci([np.mean([stat(d, d["sc"][a] - d["sc"][c], "we", ps) for d in sel]) for ps in BS])} logloss {ci([np.mean([stat(d, d["ll"][a] - d["ll"][c], "wm", ps) for d in sel]) for ps in BS])}', flush=True)
