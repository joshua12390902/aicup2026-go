"""E24 / E25 (2026-11-11): question models with the info features (who made the last move, direction of the handicap-1 games; qset_big.py PAR / H1S, tag x<XTAG>)
against the same models without, pooled over several single-colour evaluations (joint bootstrap over players; players are shared between the evaluations).
Forms: every family alone, d1q (GBM .5 + set .5), d1qm (GBM .5 + set .25 + mt0 .25). micro = all questions; eq = sizes 5/10/15/20 (>= 200 questions) weighted equally.
  python experiments/qinfo_cmp.py XTAG [EVAL ...]      EVAL = TAGPREFIX:SUFFIX, default: D2:k0_q0esRD2 D1:k0_q0esRD1 D2:k1_q1esRD2"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; xt = sys.argv[1]; evs = sys.argv[2:] or ['D2:k0_q0esRD2', 'D1:k0_q0esRD1', 'D2:k1_q1esRD2']
def fam(n, t, suf):
    a, b = f'{O}/{n}_{t}{suf}.npy', f'{O}/{n}N_{t}{suf}.npy'; return (np.load(a) + np.load(b)) / 2 if os.path.exists(a) and os.path.exists(b) else None
FORMS = {'GBM': (1, 0, 0), 'set': (0, 1, 0), 'mt0': (0, 0, 1), 'd1q form (GBM .5 + set .5)': (.5, .5, 0), 'd1qm form (GBM .5 + set .25 + mt0 .25)': (.5, .25, .25)}
D = {}
for e in evs:
    tp, suf = e.split(':'); q = np.load(f'{O}/q_{suf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; B = [fam('gbm', tp, suf), fam('set', tp, suf), fam('set', tp + 'mt0', suf)]; X = [fam('gbm', tp + 'x' + xt, suf), fam('set', tp + 'x' + xt, suf), fam('set', tp + 'x' + xt + 'mt0', suf)]
    sizes = [n for n in (5, 10, 15, 20) if (qn == n).sum() >= 200]; we = np.zeros(len(qy))
    for n in sizes: we[qn == n] = 1 / (qn == n).sum() / len(sizes)
    d = dict(qp=qp, qn=qn, we=we, wm=np.ones(len(qy)) / len(qy), idx={p: np.flatnonzero(qp == p) for p in np.unique(qp)}, diff={}, ll={}, lvl={})
    for k, w in FORMS.items():
        if any(w_ and (b is None or x is None) for w_, b, x in zip(w, B, X)): continue
        pb = sum(w_ * b for w_, b in zip(w, B) if w_); px = sum(w_ * x for w_, x in zip(w, X) if w_); d['diff'][k] = scores(decide(px), qy) - scores(decide(pb), qy); d['ll'][k] = -np.log(px[np.arange(len(qy)), qy] + 1e-9) + np.log(pb[np.arange(len(qy)), qy] + 1e-9)
        d['lvl'][k] = (scores(decide(pb), qy), scores(decide(px), qy))
    D[e] = d
players = np.unique(np.concatenate([d['qp'] for d in D.values()])); r = np.random.default_rng(0); BS = [r.choice(players, len(players)) for _ in range(1000)]
def stat(d, x, wt, ps=None):
    ii = np.arange(len(d['qp'])) if ps is None else np.concatenate([d['idx'][p] for p in ps if p in d['idx']]); return (x[ii] * d[wt][ii]).sum() / d[wt][ii].sum()
ci = lambda o: f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
for e, d in D.items():
    print(f'== {e}: {len(d["qp"])} questions, sizes ' + ' '.join(f'n{n}:{int((d["qn"] == n).sum())}' for n in (5, 10, 15, 20)))
    for k in d['diff']:
        b, x = d['lvl'][k]; print(f'  {k:40s} base micro {b.mean():.4f} eq {stat(d, b, "we"):.4f} -> +{xt} micro {x.mean():.4f} eq {stat(d, x, "we"):.4f} | micro {ci([stat(d, d["diff"][k], "wm", ps) for ps in BS])} eq {ci([stat(d, d["diff"][k], "we", ps) for ps in BS])} logloss {ci([stat(d, d["ll"][k], "wm", ps) for ps in BS])} | by size ' + ' '.join(f'n{n} {d["diff"][k][d["qn"] == n].mean():+.4f}' for n in (5, 10, 15, 20)), flush=True)
if len(D) > 1:
    print(f'== POOLED over {len(D)} evaluations (mean of the per-evaluation differences, joint bootstrap over players)')
    for k in FORMS:
        ds = [d for d in D.values() if k in d['diff']]
        if len(ds) == len(D): print(f'  {k:40s} micro {ci([np.mean([stat(d, d["diff"][k], "wm", ps) for d in ds]) for ps in BS])} eq {ci([np.mean([stat(d, d["diff"][k], "we", ps) for d in ds]) for ps in BS])} logloss {ci([np.mean([stat(d, d["ll"][k], "wm", ps) for d in ds]) for ps in BS])}', flush=True)
        # by size, pooled
    for k in ('d1q form (GBM .5 + set .5)', 'd1qm form (GBM .5 + set .25 + mt0 .25)'):
        ds = [d for d in D.values() if k in d['diff']]
        if len(ds) == len(D):
            out = []
            for n in (5, 10, 15, 20):
                o = [np.mean([d['diff'][k][np.concatenate([d['idx'][p] for p in ps if p in d['idx']])][d['qn'][np.concatenate([d['idx'][p] for p in ps if p in d['idx']])] == n].mean() for d in ds]) for ps in BS[:300]]; out.append(f'n{n} {np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]')
            print(f'  {k:40s} by size: ' + '  '.join(out), flush=True)
