"""Pair memory as a natural experiment (2026-11-15 evening).  The identity networks are cross-fitted by GAME fold (a hash of the game index, i.e. random): the
network that scores game G has seen every other game except those of G's own fold. Take the games G (player p, opponent identified as o at >= 0.5) whose pair has
exactly ONE other recorded game B (in p's file with o identified, or in o's file with p identified, at >= 0.5). With probability 1/5 B is in G's fold - then the
network that scored G has NO memory of this pair; otherwise it has seen B. If the identification of G is more confident when B was seen, the networks use pair
memory - which does not exist on the test (no other game of a test player is in the training files).
  python pair_memory2.py [OIDFILE=data_proc/exp/idnet/oid_t2w.npz]"""
import sys, os
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); f = sys.argv[1] if len(sys.argv) > 1 else 'data_proc/exp/idnet/oid_t2w.npz'
o = np.load(f); idx = o['idx'].astype(np.int64); g = np.load('data_proc/v11/games.npz'); pl = g['player'][idx].astype(np.int64); NPL = len(o['plab']); t1 = o['topi'][:, 0].astype(np.int64); p1 = o['topp'][:, 0].astype(np.float64); gf = (idx * 2654435761 % 1000003) % 5
assert 'fold' not in o.files or (o['fold'] == gf).all(), 'game folds differ from the formula'
m5 = (o['train'][:, :10].sum(1) > .5) & (p1 >= .5); rows = np.flatnonzero(m5); a = np.minimum(pl[rows], t1[rows]); b = np.maximum(pl[rows], t1[rows]); pair = a * NPL + b; fwd = pl[rows] < t1[rows]   # unordered pair; fwd = stored by the smaller id
u, inv, cnt = np.unique(pair, return_inverse=True, return_counts=True)
def report(k):
    sel = np.flatnonzero(cnt[inv] == k)   # games whose pair has exactly k linking games (k - 1 others)
    order = np.argsort(inv[sel], kind='stable'); S = sel[order].reshape(-1, k); F = gf[rows[S]]; Pp = p1[rows[S]]; own = pl[rows[S]]
    for j in range(k):
        others = [c for c in range(k) if c != j]; seen = np.stack([F[:, c] != F[:, j] for c in others], 1); ns = seen.sum(1); same_file = np.stack([own[:, c] == own[:, j] for c in others], 1)
        if j == 0: R = {v: [] for v in range(k)}; RS = {('same file', 0): [], ('same file', 1): [], ('other file', 0): [], ('other file', 1): []}
        for v in range(k): R[v].append(Pp[ns == v, j])
        if k == 2:
            for nm, msk in (('same file', same_file[:, 0]), ('other file', ~same_file[:, 0])):
                for v in (0, 1): RS[(nm, v)].append(Pp[msk & (ns == v), j])
    print(f'pairs with exactly {k} linking games ({len(S)} pairs, {len(S) * k} games; every game identified at >= 0.5 by the network of its own fold):')
    for v in range(k):
        x = np.concatenate(R[v]); print(f'   {v} of the {k - 1} other game(s) seen by the scoring network: n {len(x):6d} | mean posterior of the identification {x.mean():.4f} +- {x.std() / np.sqrt(len(x)):.4f} | identified at > 0.9: {(x > .9).mean():.4f} +- {np.sqrt((x > .9).mean() * (1 - (x > .9).mean()) / len(x)):.4f} | > 0.99: {(x > .99).mean():.4f}')
    if k == 2:
        for nm in ('same file', 'other file'):
            x0, x1 = np.concatenate(RS[(nm, 0)]), np.concatenate(RS[(nm, 1)]); print(f'   the other game is in the {nm:10s} ({"p stored both games" if nm == "same file" else "the opponent stored the other game"}): unseen n {len(x0)} mean {x0.mean():.4f} > 0.9 {(x0 > .9).mean():.4f} | seen n {len(x1)} mean {x1.mean():.4f} > 0.9 {(x1 > .9).mean():.4f} | difference in > 0.9: {(x1 > .9).mean() - (x0 > .9).mean():+.4f} +- {np.sqrt((x0 > .9).mean() * (1 - (x0 > .9).mean()) / len(x0)):.4f}')
for k in (2, 3, 4): report(k)
