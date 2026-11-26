"""E29: paired comparison of two versions of the opponent-identity channel (two XTAGs of experiments/qset_big.py XCH= runs) on the same single-colour questions,
pooled over the evaluations (joint bootstrap over players).  Forms: GBM family, set family, d1q (GBM .5 + set .5).  eq = sizes 5/10/15/20 weighted equally.
  python experiments/oid_cmp.py NEW OLD [EVAL ...]      EVAL = TAGPREFIX:SUFFIX, default: D2:k0_q0esRD2 D1:k0_q0esRD1 D2:k1_q1esRD2;  OLD = '-' compares with no channel"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; new, old = sys.argv[1], sys.argv[2]; evs = sys.argv[3:] or ['D2:k0_q0esRD2', 'D1:k0_q0esRD1', 'D2:k1_q1esRD2']
fam = lambda n, t, suf: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
FORMS = {'GBM': (1, 0), 'set': (0, 1), 'd1q form (GBM .5 + set .5)': (.5, .5)}; D = {}
for e in evs:
    tp, suf = e.split(':'); q = np.load(f'{O}/q_{suf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; tb = tp if old == '-' else tp + 'x' + old; B = [fam('gbm', tb, suf), fam('set', tb, suf)]; X = [fam('gbm', tp + 'x' + new, suf), fam('set', tp + 'x' + new, suf)]
    sizes = [n for n in (5, 10, 15, 20) if (qn == n).sum() >= 200]; we = np.zeros(len(qy))
    for n in sizes: we[qn == n] = 1 / (qn == n).sum() / len(sizes)
    d = dict(qp=qp, qn=qn, we=we, wm=np.ones(len(qy)) / len(qy), idx={p: np.flatnonzero(qp == p) for p in np.unique(qp)}, diff={}, ll={}, lvl={})
    for k, w in FORMS.items():
        pb = sum(w_ * b for w_, b in zip(w, B) if w_); px = sum(w_ * x for w_, x in zip(w, X) if w_); d['diff'][k] = scores(decide(px), qy) - scores(decide(pb), qy); d['ll'][k] = -np.log(px[np.arange(len(qy)), qy] + 1e-9) + np.log(pb[np.arange(len(qy)), qy] + 1e-9); d['lvl'][k] = (scores(decide(pb), qy), scores(decide(px), qy))
    D[e] = d
players = np.unique(np.concatenate([d['qp'] for d in D.values()])); r = np.random.default_rng(0); BS = [r.choice(players, len(players)) for _ in range(1000)]
def stat(d, x, wt, ps=None, m=None):
    ii = np.arange(len(d['qp'])) if ps is None else np.concatenate([d['idx'][p] for p in ps if p in d['idx']])
    if m is not None: ii = ii[m[ii]]
    return (x[ii] * d[wt][ii]).sum() / d[wt][ii].sum()
ci = lambda o: f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
print(f'channel "{new}" against {"no channel" if old == "-" else "channel " + chr(34) + old + chr(34)}')
for e, d in D.items():
    print(f'== {e}: {len(d["qp"])} questions')
    for k in FORMS:
        b, x = d['lvl'][k]; print(f'  {k:28s} old micro {b.mean():.4f} eq {stat(d, b, "we"):.4f} -> new micro {x.mean():.4f} eq {stat(d, x, "we"):.4f} | micro {ci([stat(d, d["diff"][k], "wm", ps) for ps in BS])} eq {ci([stat(d, d["diff"][k], "we", ps) for ps in BS])} logloss {ci([stat(d, d["ll"][k], "wm", ps) for ps in BS])}', flush=True)
if len(D) > 1:
    print(f'== POOLED over {len(D)} evaluations (mean of the per-evaluation differences, joint bootstrap over players)')
    for k in FORMS: print(f'  {k:28s} micro {ci([np.mean([stat(d, d["diff"][k], "wm", ps) for d in D.values()]) for ps in BS])} eq {ci([np.mean([stat(d, d["diff"][k], "we", ps) for d in D.values()]) for ps in BS])} logloss {ci([np.mean([stat(d, d["ll"][k], "wm", ps) for d in D.values()]) for ps in BS])}', flush=True)
    k = 'd1q form (GBM .5 + set .5)'; print('  d1q form by size: ' + '  '.join(f'n{n} ' + ci([np.mean([stat(d, d["diff"][k], "wm", ps, d["qn"] == n) for d in D.values() if (d["qn"] == n).sum() >= 200]) for ps in BS]) for n in (5, 10, 15, 20)))
