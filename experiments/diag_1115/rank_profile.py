"""E29 idea (2026-11-15): replace the identified opponent's LABEL (the mode of that player's single-game ranks) by a RANK PROFILE of that player - the distribution
of the labels of the players they were paired with in even games (in an even game both players hold the same rank at game time). A player who was always 3-dan
then says "3-dan" sharply, a player who moved from 1-dan to 4-dan says so too.  Profiles come from confident identifications inside the training set:
  - games stored under o whose opponent is identified as q: q's label is a sample of o's rank at game time
  - games stored under p whose opponent is identified as o: p's label (p is known exactly) is a sample of o's rank at game time
Cross-fitted by PLAYER fold: the profiles used for the rows of a player of fold f contain no label of any fold-f player (in particular not the player's own).
Per-game features: sum over the top-5 identified players of posterior x profile (10 numbers), next to the usual 12. Value measured as in chan_value_cond.py
(conditional on the KataGo stackers; D2 games; LightGBM cross-fitted by player fold).
  python rank_profile.py OIDFILE(with topi/topp for all folds) [MINPOST=0.5] [KAPPA=3]"""
import os, sys
import numpy as np, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); f = sys.argv[1]; MINP = float(sys.argv[2]) if len(sys.argv) > 2 else .5; KAP = float(sys.argv[3]) if len(sys.argv) > 3 else 3.
o = np.load(f); idx = o['idx']; g = np.load('data_proc/v11/games.npz'); pl = g['player'][idx].astype(np.int64); lab = g['label'][idx].astype(int); hd = g['hd'][idx].astype(int); col = g['color'][idx].astype(int); plab = o['plab']; NP = len(plab)
z = np.load('runs/cv_ABD2d0_v5/oof.npz'); zo = np.load('runs/cv_ABD2o0/oof.npz'); pf = np.full(NP, -1); pf[z['player']] = z['fold']; ti = o['topi'].astype(np.int64); tp = o['topp'].astype(np.float64); valid = o['train'][:, :10].sum(1) > .5
# confident identifications in even games: (storing player p, identified opponent q, weight)
c = valid & (hd == 0) & (tp[:, 0] >= MINP); P_, Q_, W_ = pl[c], ti[c, 0], tp[c, 0]; print(f'{f}: {c.sum()} even games with an opponent identified at >= {MINP} ({c.sum() / (valid & (hd == 0)).sum():.3f} of the even games)')
# generic relation label(opponent) | label(player), for the prior of a profile
M = np.zeros((10, 10)); np.add.at(M, (plab[P_], plab[Q_]), W_); M = (M + M.T) / 2; M = M / M.sum(1, keepdims=True)
def profiles(excl_fold):   # [NP, 10] rank profiles without any label of a player in excl_fold (excl_fold = -1: all players, for test rows)
    R = np.zeros((NP, 10)); k1 = pf[Q_] != excl_fold; np.add.at(R, (P_[k1], plab[Q_[k1]]), W_[k1])   # o = storing player, sample = label of the identified opponent
    k2 = pf[P_] != excl_fold; np.add.at(R, (Q_[k2], plab[P_[k2]]), W_[k2])                           # o = identified opponent, sample = label of the storing player
    n = R.sum(1); R = (R + KAP * M[plab]) / (n + KAP)[:, None]; return R, n
base_rate = np.bincount(plab, minlength=10) / NP; key = z['key'].astype(np.int64); pos = np.full(int(max(idx.max(), key.max())) + 1, -1); pos[idx] = np.arange(len(idx)); r = pos[key]; ok = (r >= 0); ok[ok] = valid[r[ok]] & (hd[r[ok]] <= 1); m = np.flatnonzero(ok); rr = r[m]
y = z['label'][m].astype(int); pm = z['player'][m]; fm = z['fold'][m]; base = np.c_[np.log(z['probs'][m] + 1e-9), np.log(zo['probs'][m] + 1e-9), hd[rr], col[rr]].astype(np.float32); T12 = o['train'][rr]
RP = np.zeros((len(m), 10)); OH = np.zeros((len(m), 10)); NS = np.zeros(len(m)); rest = 1 - tp[rr].sum(1)
for fd in range(5):
    R, n = profiles(fd); s = fm == fd; RP[s] = (tp[rr[s]][:, :, None] * R[ti[rr[s]]]).sum(1) + rest[s, None] * base_rate; NS[s] = (tp[rr[s]] * np.log1p(n[ti[rr[s]]])).sum(1)
    OH[s] = (tp[rr[s]][:, :, None] * np.eye(10)[plab[ti[rr[s]]]]).sum(1) + rest[s, None] * base_rate
R_all, n_all = profiles(-1); act = n_all >= 10; ent = lambda P: -(P * np.log(P + 1e-12)).sum(1)
print(f'profiles: players with >= 10 weighted samples {act.sum()} of {NP}; share of the profile on the own label, mean over those players {R_all[act, plab[act]].mean():.3f} (generic relation {np.mean(np.diag(M)[plab[act]]):.3f}); entropy mean {ent(R_all[act]).mean():.3f} vs generic {ent(M[plab[act]]).mean():.3f}; 10/50/90% of the own-label share {np.round(np.quantile(R_all[act, plab[act]], [.1, .5, .9]), 2)}')
prm = dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=.9, bagging_fraction=.7, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=4, seed=1)
def cv(X):
    P = np.zeros((len(y), 10)); rg = np.random.default_rng(0)
    for fd in range(5):
        tr = fm != fd; inner = np.isin(pm, rg.choice(np.unique(pm[tr]), int(.1 * len(np.unique(pm[tr]))), replace=False)); a, b = tr & ~inner, tr & inner
        bst = lgb.train(prm, lgb.Dataset(X[a], y[a]), 800, valid_sets=[lgb.Dataset(X[b], y[b])], callbacks=[lgb.early_stopping(40, verbose=False)]); P[fm == fd] = bst.predict(X[fm == fd])
    return -np.log(P[np.arange(len(y)), y] + 1e-9)
def pse(d):
    u, inv = np.unique(pm, return_inverse=True); s = np.bincount(inv, weights=d); n = np.bincount(inv); return float(np.sqrt(len(u) / (len(u) - 1) * ((s - d.mean() * n) ** 2).sum()) / len(d))
lb = cv(base); l12 = cv(np.c_[base, T12]); loh = cv(np.c_[base, T12, OH]); lrp = cv(np.c_[base, T12, RP, NS]); lrp2 = cv(np.c_[base, T12[:, 10:], RP, NS])
print(f'{len(m)} D2 games; conditional information over the KataGo stackers (nats per game):')
print(f'   12 identity features (current channel)                    {np.mean(lb - l12):+.4f} +- {pse(lb - l12):.4f}')
print(f'   + top-5 one-hot label mix (control: same information)     {np.mean(lb - loh):+.4f}   (over the 12: {np.mean(l12 - loh):+.4f} +- {pse(l12 - loh):.4f})')
print(f'   + rank profiles of the top-5 players (cross-fitted)       {np.mean(lb - lrp):+.4f}   (over the 12: {np.mean(l12 - lrp):+.4f} +- {pse(l12 - lrp):.4f})')
print(f'   rank profiles instead of the label posterior              {np.mean(lb - lrp2):+.4f}   (over the 12: {np.mean(l12 - lrp2):+.4f} +- {pse(l12 - lrp2):.4f})')
cf = T12[:, 10] > .9; print(f'   on games with largest player posterior > 0.9 ({cf.mean():.3f}): 12 features {np.mean((lb - l12)[cf]):+.4f}, with profiles {np.mean((lb - lrp)[cf]):+.4f} (difference {np.mean((l12 - lrp)[cf]):+.4f} +- {pse(np.where(cf, l12 - lrp, 0.)) / max(cf.mean(), 1e-9):.4f})')
