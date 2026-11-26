"""Pair memory, measured inside the training set (2026-11-15 evening).  On the test, an identified opponent o of a test player t has NO other recorded game with t
(the organisers removed the games of the test players from the training files: experiments/diag_1115/hidden_games.py). In the harness a held-out player p and an
identified opponent o often have other recorded games together (in p's file and in o's file), which the identity network has seen. Is the value of the channel
concentrated in such repeat pairs?
Per game with an opponent identified at > 0.9: the number of OTHER games linking the two players (both directions, identifications at >= 0.5), then by bucket
the label relation, the channel's out-of-fold accuracy / log-loss for the storing player's rank, and how often the pair is of the same player fold.
  python pair_memory.py [OIDFILE=data_proc/exp/idnet/oid_t2w.npz] [STACKTAG=t2wp]"""
import sys, os
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); f = sys.argv[1] if len(sys.argv) > 1 else 'data_proc/exp/idnet/oid_t2w.npz'; st = sys.argv[2] if len(sys.argv) > 2 else 't2wp'
o = np.load(f); c = np.load(f'data_proc/exp/idnet/oidstack_{st}.npz'); idx = o['idx']; g = np.load('data_proc/v11/games.npz'); pl = g['player'][idx].astype(np.int64); hd = g['hd'][idx].astype(int); col = g['color'][idx].astype(int); lab = g['label'][idx].astype(int)
plab = o['plab'].astype(int); NPL = len(plab); t1 = o['topi'][:, 0].astype(np.int64); p1 = o['topp'][:, 0].astype(np.float64); ok = c['ok']; P = c['oof'].astype(np.float64); pri = c['prior_all']
m5 = ok & (p1 >= .5); code = pl * NPL + t1; rev = t1 * NPL + pl; u, cnt = np.unique(code[m5], return_counts=True); d = dict(zip(u.tolist(), cnt.tolist()))
fw = np.array([d.get(int(v), 0) for v in code]); bw = np.array([d.get(int(v), 0) for v in rev]); other = fw + bw - m5.astype(int)   # other games linking the two players (the game itself excluded)
m9 = ok & (p1 > .9); print(f'{f} / channel {st}: {int(ok.sum())} games with the channel; opponent identified at > 0.9 in {m9.mean():.3f}, at >= 0.5 in {m5.mean():.3f}')
ll = -np.log(P[np.arange(len(lab)), lab] + 1e-9); base = -np.log(pri[lab]); acc = P.argmax(1) == lab; same = plab[t1] == lab
print('games with an opponent identified at > 0.9, by the number of OTHER recorded games between the two players:')
for lo, hi in ((0, 0), (1, 1), (2, 4), (5, 19), (20, 10**9)):
    s = m9 & (other >= lo) & (other <= hi); e = s & (hd == 0)
    print(f'   other games {lo}{"" if lo == hi else "-" + (str(hi) if hi < 10**9 else "")}: {s.sum() / m9.sum():.3f} of them | even games: opponent label = own label {same[e].mean():.3f}, |difference| {np.abs(plab[t1][e] - lab[e]).mean():.3f} | channel accuracy {acc[s].mean():.3f}, log-loss {ll[s].mean():.3f} (prior {base[s].mean():.3f}), mean largest class prob {P[s].max(1).mean():.3f} | mean posterior of the identification {p1[s].mean():.3f}')
s0 = m9 & (other == 0); s1 = m9 & (other > 0); print(f'summary: no other game {s0.sum() / m9.sum():.3f} of the confident identifications (channel accuracy {acc[s0].mean():.3f}, log-loss {ll[s0].mean():.3f}) | some other game {s1.sum() / m9.sum():.3f} ({acc[s1].mean():.3f}, {ll[s1].mean():.3f}) | calibration: mean probability given to the true class {np.exp(-ll[s0]).mean():.3f} vs {np.exp(-ll[s1]).mean():.3f}, mean largest class probability {P[s0].max(1).mean():.3f} vs {P[s1].max(1).mean():.3f}')
# is the confidence itself a product of pair memory?  share of games identified at > 0.9 by the number of other games the pair has (pairs from the >= 0.5 identifications)
print('how identification confidence depends on the pair (games with an identification at >= 0.5):')
for lo, hi in ((0, 0), (1, 1), (2, 4), (5, 19), (20, 10**9)):
    s = m5 & (other >= lo) & (other <= hi); print(f'   other games {lo}{"" if lo == hi else "-" + (str(hi) if hi < 10**9 else "")}: {s.sum() / m5.sum():.3f} of the games; identified at > 0.9: {(p1[s] > .9).mean():.3f}; mean posterior {p1[s].mean():.3f}')
np.savez('data_proc/exp/diag_pair_other.npz', idx=idx, other=other.astype(np.int32), m9=m9, m5=m5)
