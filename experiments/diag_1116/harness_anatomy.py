"""Error anatomy of the harness questions with the R3 channel (oid_m12r): score by the share of games with a confidently identified opponent, by class, by size."""
import os, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; g = np.load('data_proc/v11/games.npz'); SZ = [5, 10, 15, 20]; o = np.load('data_proc/exp/idnet/oid_t25nbm12.npz'); idx = o['idx'].astype(np.int64)
tp = np.full(len(g['hd']), np.nan); tp[idx] = np.where(o['train'][:, :10].sum(1) > .5, o['topp'][:, 0], np.nan)
fam = lambda n, t, suf: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
def build(ref, seed, K):
    zr = np.load(f'runs/cv_AB{ref}d{K}_v5/oof.npz'); key = zr['key'].astype(np.int64); hd = g['hd'][key]; col = g['color'][key].astype(int)
    by = {int(p): s.values for p, s in pd.Series(np.arange(len(key))).groupby(zr['player'])}; rq = np.random.default_rng(seed); out = []
    for p in sorted(by):
        ii = by[p]; ii = ii[hd[ii] < 2]
        for _ in range(2):
            c = int(rq.integers(0, 2)); jj = ii[col[ii] == c]; jj = jj if len(jj) >= 5 else ii[col[ii] == 1 - c]
            if len(jj) >= 5:
                q = rq.choice(jj, min(int(rq.choice(SZ)), len(jj)), replace=False); t = tp[key[q]]
                out.append((p, len(q), np.nanmean(t > .5) if np.isfinite(t).any() else 0., np.nanmean(t > .9) if np.isfinite(t).any() else 0., np.isfinite(t).mean(), (hd[q] == 1).mean()))
    return np.array(out)
R = []
for tp_, seed, K in (('D2', 0, 0), ('D1', 0, 0), ('D2', 1, 1)):
    suf = f'k{K}_q{seed}esR{tp_}'; q = np.load(f'{O}/q_{suf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; H = build(tp_, seed, K); assert (H[:, 0] == qp).all() and (H[:, 1] == qn).all()
    P0 = (fam('gbm', tp_, suf) + fam('set', tp_, suf)) / 2; P1 = (fam('gbm', tp_ + 'xoid_m12r', suf) + fam('set', tp_ + 'xoid_m12r', suf)) / 2; P2 = (fam('gbm', tp_ + 'xoid_t25nbmp', suf) + fam('set', tp_ + 'xoid_t25nbmp', suf)) / 2
    a1 = decide(P1); R.append(pd.DataFrame(dict(y=qy, n=qn, s5=H[:, 2], s9=H[:, 3], hd=H[:, 5], sc0=scores(decide(P0), qy), sc1=scores(a1, qy), sc2=scores(decide(P2), qy), a=a1, ex=(a1 == qy), adj=(abs(a1 - qy) == 1), far=(abs(a1 - qy) >= 2), mx=P1.max(1), cid=(qn * H[:, 2]).round())))
D = pd.concat(R); print(len(D), 'questions; score no channel %.4f, R2 channel %.4f, R3 channel %.4f; exact %.3f adjacent %.3f far %.3f' % (D.sc0.mean(), D.sc2.mean(), D.sc1.mean(), D.ex.mean(), D.adj.mean(), D.far.mean()))
print('\nby the number of games with an opponent identified > .5 (fused posterior):')
for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 7), (8, 20)):
    m = (D.cid >= lo) & (D.cid <= hi); d = D[m]; print(f'  {lo:2d}-{hi:2d}: {m.mean():.3f} of questions | no channel {d.sc0.mean():.4f} R2 {d.sc2.mean():.4f} R3 {d.sc1.mean():.4f} | exact {d.ex.mean():.3f} adjacent {d.adj.mean():.3f} far {d.far.mean():.3f} | mean size {d.n.mean():.1f}')
print('\nby size x identified share (> .5):')
for n in SZ:
    for lo, hi in ((-1, .2), (.2, .4), (.4, .6), (.6, 1.01)):
        m = (D.n == n) & (D.s5 > lo) & (D.s5 <= hi); d = D[m]; print(f'  n{n:2d} share ({max(lo,0):.1f},{min(hi,1):.1f}]: {m.sum():5d} | no channel {d.sc0.mean():.4f} R3 {d.sc1.mean():.4f} gain {d.sc1.mean() - d.sc0.mean():+.4f}')
print('\nby true class:'); L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
for c in range(10):
    d = D[D.y == c]; print(f'  {L[c]:3s} {len(d):5d} | no channel {d.sc0.mean():.4f} R3 {d.sc1.mean():.4f} | exact {d.ex.mean():.3f} adj {d.adj.mean():.3f} far {d.far.mean():.3f} | answered one below {(d.a == c - 1).mean():.3f} one above {(d.a == c + 1).mean():.3f} | identified share {d.s5.mean():.3f}')
print('\nupper bound if every adjacent miss became exact: %.4f; if every far miss became adjacent: %.4f' % (D.sc1.mean() + D.adj.mean() * (1 - np.exp(-1)), D.sc1.mean() + (D.far * (np.exp(-1) - (D.sc1 > 0) * 0)).mean()))
print('by confidence of the answer (largest posterior):')
for lo, hi in ((0, .4), (.4, .5), (.5, .6), (.6, .7), (.7, .8), (.8, .9), (.9, 1.01)):
    d = D[(D.mx >= lo) & (D.mx < hi)]; print(f'  [{lo:.1f},{hi:.1f}): {len(d) / len(D):.3f} | score {d.sc1.mean():.4f} exact {d.ex.mean():.3f}')
