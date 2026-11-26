"""E31 leak test of the rank profiles (experiments/oid_stack.py, OID_PROFILE=1), by perturbation instead of by reading the code: change the labels of ALL players of
one player fold and recompute the profile features of that fold's rows. With the two global aggregates (the 10x10 co-occurrence prior Mg and the class rates) held
fixed, a row's features may change only through the identified opponents that are themselves in the fold (their own label enters the smoothing prior of their profile -
the opponent's label is the legitimate input of the channel); rows whose top-5 opponents are all outside the fold must be bit-identical. Then the size of the change of
the two global aggregates when one fold's labels are permuted (the only path left for a fold's labels into its own features).
  python profile_leak_test.py [OIDFILE=data_proc/exp/idnet/oid_t2w.npz]"""
import sys, os
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); f = sys.argv[1] if len(sys.argv) > 1 else 'data_proc/exp/idnet/oid_t2w.npz'; o = np.load(f); idx = o['idx']; g = np.load('data_proc/v11/games.npz'); pl = g['player'][idx]; hd = g['hd'][idx].astype(np.float32); col = g['color'][idx].astype(np.float32)
zf = np.load('runs/cv_ABD2d0_v5/oof.npz'); pf = np.full(int(max(pl.max(), zf['player'].max())) + 1, -1); pf[zf['player']] = zf['fold']; fold = pf[pl]
MINP, KAP = .5, 3.; plab0 = o['plab'].astype(np.int64); NPL = len(plab0); ti = o['topi'].astype(np.int64); tp = o['topp'].astype(np.float64); pfl = pf[:NPL]
c_ = (o['train'][:, :10].sum(1) > .5) & ((hd == 0) | (hd == 1)) & (tp[:, 0] >= MINP); P_, Q_, W_ = pl[c_].astype(np.int64), ti[c_, 0], tp[c_, 0]; e_ = hd[c_] == 0
def glob(plab): Mg = np.zeros((10, 10)); np.add.at(Mg, (plab[P_[e_]], plab[Q_[e_]]), W_[e_]); Mg = (Mg + Mg.T) / 2; return Mg / Mg.sum(1, keepdims=True), np.bincount(plab, minlength=10) / NPL
def feats(plab, Mg, brate, fd):
    R = np.zeros((NPL, 10)); k1 = pfl[Q_] != fd; np.add.at(R, (P_[k1], plab[Q_[k1]]), W_[k1]); k2 = pfl[P_] != fd; np.add.at(R, (Q_[k2], plab[P_[k2]]), W_[k2]); n = R.sum(1); R = (R + KAP * Mg[plab]) / (n + KAP)[:, None]
    s_ = fold == fd; t_, p_ = ti[s_], tp[s_]; return np.c_[(p_[:, :, None] * R[t_]).sum(1) + (1 - p_.sum(1))[:, None] * brate, (p_ * np.log1p(n[t_])).sum(1)], s_
Mg0, br0 = glob(plab0); r = np.random.default_rng(0); print(f'{f}: {len(idx)} training games, {NPL} players, profile samples {int(c_.sum())}; players without a fold {(pfl < 0).sum()}')
for fd in range(5):
    A, s_ = feats(plab0, Mg0, br0, fd); pl2 = plab0.copy(); m = pfl == fd; pl2[m] = (plab0[m] + r.integers(1, 10, m.sum())) % 10   # every label of the fold is changed
    B, _ = feats(pl2, Mg0, br0, fd); d = np.abs(A - B).max(1); infold = (pfl[ti[s_]] == fd) & (tp[s_] > 0); anyin = infold.any(1)
    Mg1, br1 = glob(np.where(m, r.permutation(plab0[m])[np.cumsum(m) - 1], plab0)); C, _ = feats(plab0, Mg1, br1, fd)
    print(f'fold {fd}: {int(s_.sum())} rows of {int(m.sum())} players | no top-5 opponent in the fold: {int((~anyin).sum())} rows, largest feature change {d[~anyin].max():.2e} | '
          f'some top-5 opponent in the fold: {int(anyin.sum())} rows, changed {np.mean(d[anyin] > 1e-12):.3f} | global aggregates after permuting the fold\'s labels: '
          f'largest change of Mg {np.abs(Mg1 - Mg0).max():.4f}, of the class rates {np.abs(br1 - br0).max():.4f}, of any feature of the fold\'s rows {np.abs(C - A).max():.4f} (mean {np.abs(C - A)[:, :10].mean():.5f})')
# the strict alternative: the two global aggregates estimated WITHOUT the fold (pairs with both players outside it) - how far are the fold's features from the ones used?
def glob_excl(fd): k = e_ & (pfl[P_] != fd) & (pfl[Q_] != fd); Mg = np.zeros((10, 10)); np.add.at(Mg, (plab0[P_[k]], plab0[Q_[k]]), W_[k]); Mg = (Mg + Mg.T) / 2; return Mg / Mg.sum(1, keepdims=True), np.bincount(plab0[pfl != fd], minlength=10) / (pfl != fd).sum()
for fd in range(5):
    A, s_ = feats(plab0, Mg0, br0, fd); Mg2, br2 = glob_excl(fd); D, _ = feats(plab0, Mg2, br2, fd); dd = np.abs(D - A)[:, :10]
    print(f'fold {fd}: aggregates without the fold - largest change of Mg {np.abs(Mg2 - Mg0).max():.4f}, of the class rates {np.abs(br2 - br0).max():.4f}; features of the fold\'s rows: mean absolute change {dd.mean():.6f}, 99.9th percentile {np.percentile(dd, 99.9):.5f}, largest {dd.max():.4f} (feature sd {A[:, :10].std():.3f})')
