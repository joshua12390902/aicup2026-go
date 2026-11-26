"""Follow-up of gap_strata.py: in the stratum 'opponents identified at > 0.9', which INPUT differs between harness and test questions - the no-channel posterior,
the channel-only posterior (sum of the per-game channel evidence) or their agreement?  Same definitions on both sides; label-free on the test side; the harness side
also shows the truth (how often the channel-only answer / the no-channel answer is right) for reference.     python gap_strata2.py DIR"""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
D = sys.argv[1]; K = 10; Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.)); SZ = (5, 10, 15, 20)
o = np.load('data_proc/exp/idnet/oid_t2w.npz'); c = np.load('data_proc/exp/idnet/oidstack_t2wp.npz'); idx = o['idx']; g = np.load('data_proc/v11/games.npz'); pos = np.full(int(idx.max()) + 1, -1); pos[idx] = np.arange(len(idx)); conf = o['train'][:, 10]; lp = np.log(c['prior_all']); EV = np.log(c['oof'].astype(np.float64) + 1e-9) - lp
zr = np.load('runs/cv_ABD1d0_v5/oof.npz'); key = zr['key'].astype(np.int64); col = g['color'][key].astype(int); hd = g['hd'][key].astype(int); HD1 = hd < 2; byR = {int(p): gg.values for p, gg in pd.Series(np.arange(len(key))).groupby(zr['player'])}; byE = {p: ii[HD1[ii]] for p, ii in byR.items()}; rq = np.random.default_rng(0); Q = []
for p in sorted(byR):
    for _ in range(2):
        cc = int(rq.integers(0, 2)); jj = byE[p][col[byE[p]] == cc]; jj = jj if len(jj) >= 5 else byE[p][col[byE[p]] == 1 - cc]
        if len(jj) >= 5: Q.append((p, rq.choice(jj, min(int(rq.choice(SZ)), len(jj)), replace=False)))
O = 'data_proc/exp/qbig'; suf = 'k0_q0esRD1'; zq = np.load(f'{O}/q_{suf}.npz'); assert np.array_equal(zq['qp'], [p for p, _ in Q]); qy = zq['qy']; fam = lambda n, t: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
HB = (fam('gbm', 'D1') + fam('set', 'D1')) / 2; HX = (fam('gbm', 'D1xoid2p') + fam('set', 'D1xoid2p')) / 2
def chan_only(E): s = lp + E; s = s - s.max(1, keepdims=True); p = np.exp(s); return p / p.sum(1, keepdims=True)
ex = lambda P: P @ np.arange(K); kl = lambda P, B: (P * (np.log(P + 1e-12) - np.log(B + 1e-12))).sum(1)
HE = np.stack([EV[pos[key[ii]]].sum(0) for _, ii in Q]); HC = chan_only(HE); hn = np.array([len(ii) for _, ii in Q]); h9 = np.array([int((conf[pos[key[ii]]] > .9).sum()) for _, ii in Q])
# evidence of the confidently identified games only / of the other games only
HE9 = np.stack([EV[pos[key[ii]]][conf[pos[key[ii]]] > .9].sum(0) for _, ii in Q]); HEo = HE - HE9
ld = lambda p: np.load(f'{D}/k0_{p}D1_pernet.npz'); qid = ld('agg_gbmZ')['qid']; get = lambda p: ld(p)['pn'].astype(np.float64)
X = ((get('agg_gbmZ') + get('agg_gbmZN')) / 2 + (get('qsetZ') + get('qsetZN')) / 2) / 2; TB = (((get('agg_gbmO') + get('agg_gbmON')) / 2 + (get('qset') + get('qsetN')) / 2) / 2)[0]; TB = TB / TB.sum(1, keepdims=True)
tk = pd.Series(c['test_key'].astype(str)); tq = tk.str.split('#').str[0].values; qpos = {q: i for i, q in enumerate(qid)}; ti = np.array([qpos[q] for q in tq]); TF = c['test_f'].astype(np.float64); tn = np.bincount(ti, minlength=len(qid)); cft = o['test_f'][:, :, 10]
def qsum(V): return np.stack([np.bincount(ti, weights=V[:, j], minlength=len(qid)) for j in range(V.shape[1])], 1)
TE = [qsum(np.log(TF[k] + 1e-9) - lp) for k in range(5)]; TE9 = [qsum((np.log(TF[k] + 1e-9) - lp) * (cft[k] > .9)[:, None]) for k in range(5)]; t9k = [np.bincount(ti, weights=(cft[k] > .9).astype(float), minlength=len(qid)).astype(int) for k in range(5)]
eqm = np.isin(hn, SZ)
def row(name, hv, tv_list, hmask, tmask_list):
    h = hv[hmask].mean(); t = np.mean([tv[m].mean() for tv, m in zip(tv_list, tmask_list)]); nt = np.mean([m.sum() for m in tmask_list]); print(f'      {name:58s} harness {h:+.4f}   test {t:+.4f}   ratio {t / h if abs(h) > 1e-9 else float("nan"):.2f}   (n {int(hmask.sum())} / {nt:.0f})')
for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 4), (5, 99)):
    hm = eqm & (h9 >= lo) & (h9 <= hi); tms = [(t9k[k] >= lo) & (t9k[k] <= hi) for k in range(5)]; print(f'   opponents identified > 0.9: {lo}..{hi}   (test side: per network, statistics averaged over the five networks)')
    a_h = decide(HX); b_h = decide(HB); n_h = np.arange(len(a_h))
    row('no-channel: largest class probability', HB.max(1), [TB.max(1)] * 5, hm, tms)
    row('channel-only: largest class probability', HC.max(1), [chan_only(E).max(1) for E in TE], hm, tms)
    row('channel-only, identified games only: largest prob', chan_only(HE9).max(1), [chan_only(E).max(1) for E in TE9], hm, tms)
    row('channel-only, identified games only: KL to prior', kl(chan_only(HE9), np.exp(lp)[None]), [kl(chan_only(E), np.exp(lp)[None]) for E in TE9], hm, tms)
    row('|expected class: channel-only - no-channel|', np.abs(ex(HC) - ex(HB)), [np.abs(ex(chan_only(E)) - ex(TB)) for E in TE], hm, tms)
    row('|expected class: identified games only - no-channel|', np.abs(ex(chan_only(HE9)) - ex(HB)), [np.abs(ex(chan_only(E)) - ex(TB)) for E in TE9], hm, tms)
    row('expected class: identified games only - no-channel (signed)', ex(chan_only(HE9)) - ex(HB), [ex(chan_only(E)) - ex(TB) for E in TE9], hm, tms)
    row('channel-only answer = no-channel answer', (decide(HC) == b_h).astype(float), [(decide(chan_only(E)) == decide(TB)).astype(float) for E in TE], hm, tms)
    row('identified-games-only answer = no-channel answer', (decide(chan_only(HE9)) == b_h).astype(float), [(decide(chan_only(E)) == decide(TB)).astype(float) for E in TE9], hm, tms)
    row('with-channel models: answer changed', (a_h != b_h).astype(float), [(decide(X[k]) != decide(TB)).astype(float) for k in range(5)], hm, tms)
    row('with-channel models: |shift of the expected class|', np.abs(ex(HX) - ex(HB)), [np.abs(ex(X[k]) - ex(TB)) for k in range(5)], hm, tms)
    row('with-channel models: largest class probability', HX.max(1), [X[k].max(1) for k in range(5)], hm, tms)
    print(f'      harness truth in this stratum: no-channel score {scores(b_h, qy)[hm].mean():.4f}, with-channel {scores(a_h, qy)[hm].mean():.4f}, channel-only {scores(decide(HC), qy)[hm].mean():.4f}, identified games only {scores(decide(chan_only(HE9)), qy)[hm].mean():.4f}; |channel-only expected class - label| {np.abs(ex(HC) - qy)[hm].mean():.3f}, |no-channel - label| {np.abs(ex(HB) - qy)[hm].mean():.3f}')
