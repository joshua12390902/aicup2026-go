"""Where does the harness -> test gap of the self-estimated channel gain come from: the INPUTS (the channel evidence and its relation to the no-channel posterior) or the
trained question models?  The same model-free statistic on both sides: fuse the no-channel question posterior with the summed per-game channel evidence
(posterior proportional to base * exp(lambda * sum of evidence)), and take the self-estimated gain of the fused answer over the base answer under the fused posterior.
Harness: D1 seed 0 k 0 questions (reproduced random stream; base = cached harness posteriors, evidence = out-of-fold channel).  Test: base = single-pipeline D1 k 0
no-channel posteriors (DIR, from the diagnostic copy of predict_stack.py), evidence = each identity network's channel output.
  python fusion_gap.py DIR [STACKTAG=t2wp]"""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
D = sys.argv[1]; st = sys.argv[2] if len(sys.argv) > 2 else 't2wp'; K = 10; Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.))
c = np.load(f'data_proc/exp/idnet/oidstack_{st}.npz'); idx = c['idx']; g = np.load('data_proc/v11/games.npz'); pos = np.full(int(idx.max()) + 1, -1); pos[idx] = np.arange(len(idx)); lp = np.log(c['prior_all']); EV = np.log(c['oof'].astype(np.float64) + 1e-9) - lp; ok = c['ok']
zr = np.load('runs/cv_ABD1d0_v5/oof.npz'); key = zr['key'].astype(np.int64); col = g['color'][key].astype(int); HD1 = g['hd'][key] < 2; byR = {int(p): gg.values for p, gg in pd.Series(np.arange(len(key))).groupby(zr['player'])}; byE = {p: ii[HD1[ii]] for p, ii in byR.items()}; rq = np.random.default_rng(0); SZ = (5, 10, 15, 20); Q = []
for p in sorted(byR):
    for _ in range(2):
        cc = int(rq.integers(0, 2)); jj = byE[p][col[byE[p]] == cc]; jj = jj if len(jj) >= 5 else byE[p][col[byE[p]] == 1 - cc]
        if len(jj) >= 5: Q.append((p, rq.choice(jj, min(int(rq.choice(SZ)), len(jj)), replace=False)))
O = 'data_proc/exp/qbig'; suf = 'k0_q0esRD1'; zq = np.load(f'{O}/q_{suf}.npz'); assert np.array_equal(zq['qp'], [p for p, _ in Q]); fam = lambda n, t: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
HB = (fam('gbm', 'D1') + fam('set', 'D1')) / 2; HX = (fam('gbm', 'D1xoid2p') + fam('set', 'D1xoid2p')) / 2 if st == 't2wp' else None; HE = np.stack([EV[pos[key[ii]]][ok[pos[key[ii]]]].sum(0) for _, ii in Q]); hn = np.array([len(ii) for _, ii in Q])
ld = lambda p: np.load(f'{D}/k0_{p}D1_pernet.npz'); z = ld('agg_gbmO'); qid = z['qid']; TB = ((ld('agg_gbmO')['pn'] + ld('agg_gbmON')['pn'])[0] / 2 + (ld('qset')['pn'] + ld('qsetN')['pn'])[0] / 2) / 2; TB = TB / TB.sum(1, keepdims=True)
tk = pd.Series(c['test_key'].astype(str)); tq = tk.str.split('#').str[0].values; qpos = {q: i for i, q in enumerate(qid)}; ti = np.array([qpos[q] for q in tq]); TF = c['test_f'].astype(np.float64)
TE = np.stack([np.stack([np.bincount(ti, weights=(np.log(TF[k] + 1e-9) - lp)[:, j], minlength=len(qid)) for j in range(K)], 1) for k in range(TF.shape[0])]); tn = np.bincount(ti, minlength=len(qid))
def fuse(B, E, lam): s = np.log(B + 1e-12) + lam * E; s = s - s.max(1, keepdims=True); p = np.exp(s); return p / p.sum(1, keepdims=True)
def gain(F, B): a, b = decide(F), decide(B); n = np.arange(len(a)); ES = F @ S; m = ES[n, a] - ES[n, b]; return m, a != b
def eq(m, n_, sizes=(5, 10, 15, 20)): return float(np.mean([m[n_ == s].mean() for s in sizes]))   # sizes weighted equally (the test has 200 questions of each size)
print(f'channel {st}: harness {len(Q)} questions (D1 seed 0 k 0), test {len(qid)} questions; values = sizes 5/10/15/20 weighted equally')
for lam in (.25, .5, 1.):
    mh, ch = gain(fuse(HB, HE, lam), HB); r = [gain(fuse(TB, TE[k], lam), TB) for k in range(TE.shape[0])]; mt = np.mean([eq(m, tn) for m, _ in r]); ct = np.mean([eq(c_.astype(float), tn) for _, c_ in r])
    print(f'  lambda {lam}: fused-over-base self-estimated gain harness {eq(mh, hn):+.4f} (changed {eq(ch.astype(float), hn):.3f}) | test {mt:+.4f} (changed {ct:.3f}; single networks ' + ' '.join(f'{eq(m, tn):+.4f}' for m, _ in r) + f') | ratio {mt / eq(mh, hn):.3f}')
kl = lambda P, B: (P * (np.log(P + 1e-12) - np.log(B + 1e-12))).sum(1); ex = lambda P: P @ np.arange(K)
def chan_only(E): s = lp + E; s = s - s.max(1, keepdims=True); p = np.exp(s); return p / p.sum(1, keepdims=True)
HC = chan_only(HE); TC = [chan_only(TE[k]) for k in range(TE.shape[0])]
for name, fh, ft in (('channel-only answer = base answer', lambda: (decide(HC) == decide(HB)).astype(float), lambda C: (decide(C) == decide(TB)).astype(float)), ('|expected class of the channel - of the base|', lambda: np.abs(ex(HC) - ex(HB)), lambda C: np.abs(ex(C) - ex(TB))),
                     ('KL(channel-only || base)', lambda: kl(HC, HB), lambda C: kl(C, TB)), ('base: largest class probability', lambda: HB.max(1), lambda C: TB.max(1)), ('base: entropy', lambda: -(HB * np.log(HB + 1e-12)).sum(1), lambda C: -(TB * np.log(TB + 1e-12)).sum(1)),
                     ('base: self-estimated score', lambda: (HB @ S)[np.arange(len(HB)), decide(HB)], lambda C: (TB @ S)[np.arange(len(TB)), decide(TB)]), ('channel-only: largest class probability', lambda: HC.max(1), lambda C: C.max(1))):
    h = eq(fh(), hn); t = np.mean([eq(ft(C), tn) for C in TC]); print(f'  {name:48s} harness {h:.4f}   test {t:.4f}   ratio {t / h:.3f}')
if HX is not None:
    mh, ch = gain(HX, HB); print(f'  trained question models, harness: self-estimated gain {eq(mh, hn):+.4f} (all questions {mh.mean():+.4f}), changed {eq(ch.astype(float), hn):.3f}; question sizes in the harness: ' + ' '.join(f'n{s} {np.mean(hn == s):.3f}' for s in SZ) + f', other sizes {np.mean(~np.isin(hn, SZ)):.3f}')
    for s in SZ: print(f'     size {s}: harness trained-model self-estimated gain {mh[hn == s].mean():+.4f} (n {(hn == s).sum()})')
