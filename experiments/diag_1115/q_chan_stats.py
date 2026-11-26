"""Label-free comparison of the opponent-identity channel at QUESTION level: the harness evaluation questions (held-out training players; experiments/qset_big.py mode 'es',
reproduced here with the same random stream and checked against the cached question file) against the 800 test questions.  Per question: games with the opponent
identified at > 0.9 / > 0.5, distinct identified opponents, and the sharpness of the channel-only posterior (sum of the per-game evidence over the question's games + prior).
A per-game comparison (experiments/diag_1115/chan_transfer.py) cannot see differences in how the games of a question go together.
  python q_chan_stats.py [OIDFILE=data_proc/exp/idnet/oid_t2w.npz] [STACKTAG=t2wp] [REF=D1] [K=0] [SEED=0]"""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); f = sys.argv[1] if len(sys.argv) > 1 else 'data_proc/exp/idnet/oid_t2w.npz'; st = sys.argv[2] if len(sys.argv) > 2 else 't2wp'; REF = sys.argv[3] if len(sys.argv) > 3 else 'D1'; K = int(sys.argv[4]) if len(sys.argv) > 4 else 0; seed = int(sys.argv[5]) if len(sys.argv) > 5 else 0
o = np.load(f); c = np.load(f'data_proc/exp/idnet/oidstack_{st}.npz'); idx = o['idx']; assert (c['idx'] == idx).all(); g = np.load('data_proc/v11/games.npz'); pos = np.full(int(idx.max()) + 1, -1); pos[idx] = np.arange(len(idx)); pr = c['prior_all']; lp = np.log(pr)
zr = np.load(f'runs/cv_AB{REF}d{K}_v5/oof.npz'); key = zr['key'].astype(np.int64); col = g['color'][key].astype(int); HD1 = g['hd'][key] < 2; byR = {int(p): gg.values for p, gg in pd.Series(np.arange(len(key))).groupby(zr['player'])}
byE = {p: ii[HD1[ii]] for p, ii in byR.items()}; rq = np.random.default_rng(seed); SZ = (5, 10, 15, 20); Q = []
for p in sorted(byR):
    for _ in range(2):
        cc = int(rq.integers(0, 2)); jj = byE[p][col[byE[p]] == cc]; jj = jj if len(jj) >= 5 else byE[p][col[byE[p]] == 1 - cc]
        if len(jj) >= 5: Q.append((p, rq.choice(jj, min(int(rq.choice(SZ)), len(jj)), replace=False)))
zq = np.load(f'data_proc/exp/qbig/q_k{K}_q{seed}esR{REF}.npz'); assert np.array_equal(zq['qp'], [p for p, _ in Q]) and np.array_equal(zq['qn'], [len(i) for _, i in Q]), 'not the cached evaluation questions'
conf = o['train'][:, 10]; top1 = o['topi'][:, 0]; ok = c['ok']; EV = np.log(c['oof'].astype(np.float64) + 1e-9) - lp
def stats(cf, t1, ev, has):   # one question: confidences, top-1 ids, evidence rows, channel present
    n = len(cf); a9 = has & (cf > .9); a5 = has & (cf > .5); s = lp + ev[has].sum(0); p = np.exp(s - s.max()); p /= p.sum()
    return [n, has.mean(), a9.sum(), a5.sum(), len(set(t1[a9])), len(set(t1[a5])), float((p * (np.log(p + 1e-12) - lp)).sum()), p.max(), a9.sum() == 0, (a9.sum() - len(set(t1[a9]))) > 0]
H = []
for p, ii in Q:
    r = pos[key[ii]]; has = (r >= 0) & ok[np.maximum(r, 0)]; H.append(stats(conf[r], top1[r], EV[r], has))
H = np.array(H, float)
tk = pd.Series(o['test_key'].astype(str)); qid = tk.str.split('#').str[0].values; qs, qi = np.unique(qid, return_inverse=True); tt = pd.read_pickle('data_proc/test_feats/test_table.pkl'); allq = tt['key'].astype(str).str.split('#').str[0]; ng = allq.value_counts()
TF = c['test_f'].astype(np.float64) if 'test_f' in c.files else c['test'].astype(np.float64)[None]; NETS = TF.shape[0]; cft = o['test_f'][:, :, 10] if 'test_f' in o.files else o['test'][None, :, 10]; t1t = o['test_topi_f'][:, :, 0] if 'test_topi_f' in o.files else None; Tt = []
for k in range(NETS):
    EVt = np.log(TF[k] + 1e-9) - lp; rows = []
    for j, q in enumerate(qs):
        m = np.flatnonzero(qi == j); n_all = int(ng[q]); s_ = stats(cft[min(k, len(cft) - 1)][m], (t1t[k][m] if t1t is not None else np.arange(len(m))), EVt[m], np.ones(len(m), bool)); s_[0] = n_all; s_[1] = len(m) / n_all; rows.append(s_)
    Tt.append(rows)
Tt = np.array(Tt, float); T1 = Tt.mean(0)   # mean over the identity networks of the per-network statistics
names = ['games', 'share of games with the channel', 'opponents identified > 0.9', 'opponents identified > 0.5', 'distinct opponents > 0.9', 'distinct opponents > 0.5', 'channel-only KL to the prior', 'channel-only largest class probability', 'share of questions with no opponent > 0.9', 'share of questions with a repeated opponent > 0.9']
print(f'{f} / channel {st}: harness {len(H)} questions of {REF} k{K} seed {seed} (single colour, handicap <= 1) | test {len(qs)} questions ({NETS} network(s): per-network statistics averaged)')
for size in (5, 10, 15, 20, None):
    h = H[H[:, 0] == size] if size else H; t = T1[T1[:, 0] == size] if size else T1; hw = np.mean([H[H[:, 0] == s_].mean(0) for s_ in (5, 10, 15, 20)], 0) if size is None else h.mean(0); tw = np.mean([T1[T1[:, 0] == s_].mean(0) for s_ in (5, 10, 15, 20)], 0) if size is None else t.mean(0)
    print(f'  size {size if size else "all (sizes weighted equally)"}: harness n {len(h)}, test n {len(t)}')
    for j in range(1, len(names)): print(f'     {names[j]:55s} harness {hw[j]:.4f}   test {tw[j]:.4f}   ratio {tw[j] / max(hw[j], 1e-9):.3f}')
