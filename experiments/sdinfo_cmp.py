"""2026-11-11: self-distilled set family (E16, alpha 0.5) on top of the info features (E25), single-colour evaluation questions; d1q form (GBM .5 + set .5).
Versions of the set family: info (tag x<XTAG>), info + self-distillation (x<XTAG>sd50). Reference: production (no info).   python experiments/sdinfo_cmp.py [XTAG=pq]"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; xt = sys.argv[1] if len(sys.argv) > 1 else 'pq'
EV = {'D2 es s0k0': ('D2', 'k0_q0esRD2'), 'D2 es s1k1': ('D2', 'k1_q1esRD2'), 'D1 es s0k0': ('D1', 'k0_q0esRD1')}
def fam(n, t, suf):
    a, b = f'{O}/{n}_{t}{suf}.npy', f'{O}/{n}N_{t}{suf}.npy'; return (np.load(a) + np.load(b)) / 2 if os.path.exists(a) and os.path.exists(b) else None
D = {}
for name, (tp, suf) in EV.items():
    q = np.load(f'{O}/q_{suf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; g0, s0, g1, s1, sd = fam('gbm', tp, suf), fam('set', tp, suf), fam('gbm', tp + 'x' + xt, suf), fam('set', tp + 'x' + xt, suf), fam('set', tp + 'x' + xt + 'sd50', suf)
    if any(v is None for v in (g0, s0, g1, s1, sd)): print(f'{name}: caches missing, skipped'); continue
    V = {'production': .5 * g0 + .5 * s0, 'info': .5 * g1 + .5 * s1, 'info + sd': .5 * g1 + .5 * sd, 'info, set = (plain + sd) / 2': .5 * g1 + .25 * s1 + .25 * sd, 'set alone, info': s1, 'set alone, info + sd': sd}
    sizes = [n for n in (5, 10, 15, 20) if (qn == n).sum() >= 200]; we = np.zeros(len(qy))
    for n in sizes: we[qn == n] = 1 / (qn == n).sum() / len(sizes)
    D[name] = dict(qp=qp, qn=qn, we=we, wm=np.ones(len(qy)) / len(qy), idx={p: np.flatnonzero(qp == p) for p in np.unique(qp)}, sc={k: scores(decide(v), qy) for k, v in V.items()}, ll={k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in V.items()})
players = np.unique(np.concatenate([d['qp'] for d in D.values()])); r = np.random.default_rng(0); BS = [r.choice(players, len(players)) for _ in range(500)]
def stat(d, x, wt, ps=None):
    ii = np.arange(len(d['qp'])) if ps is None else np.concatenate([d['idx'][p] for p in ps if p in d['idx']]); return (x[ii] * d[wt][ii]).sum() / d[wt][ii].sum()
ci = lambda o: f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
PAIRS = (('info + sd', 'info'), ('info, set = (plain + sd) / 2', 'info'), ('info + sd', 'production'), ('set alone, info + sd', 'set alone, info'))
for name, d in D.items():
    print(f'== {name}: {len(d["qp"])} questions')
    for k in d['sc']: print(f'  {k:30s} micro {d["sc"][k].mean():.4f} eq {stat(d, d["sc"][k], "we"):.4f} logloss {d["ll"][k].mean():.4f} | ' + ' '.join(f'n{n} {d["sc"][k][d["qn"] == n].mean():.3f}' for n in (5, 10, 15, 20)))
    for a, c in PAIRS: print(f'  {a} vs {c}: micro {ci([stat(d, d["sc"][a] - d["sc"][c], "wm", ps) for ps in BS])} eq {ci([stat(d, d["sc"][a] - d["sc"][c], "we", ps) for ps in BS])} logloss {ci([stat(d, d["ll"][a] - d["ll"][c], "wm", ps) for ps in BS])}', flush=True)
if len(D) > 1:
    print(f'== POOLED over {len(D)} evaluations')
    for a, c in PAIRS: print(f'  {a} vs {c}: micro {ci([np.mean([stat(d, d["sc"][a] - d["sc"][c], "wm", ps) for d in D.values()]) for ps in BS])} eq {ci([np.mean([stat(d, d["sc"][a] - d["sc"][c], "we", ps) for d in D.values()]) for ps in BS])}', flush=True)
