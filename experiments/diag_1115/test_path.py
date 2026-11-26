"""E29: how should the channel be applied to the TEST games - on the summary of the mean player posterior of the 5 fold networks, or on each network's summary
separately with the channel outputs averaged (the training rows are single-network summaries)?  NOTE (review 2026-11-15): the first build d1qy used a THIRD
path, the mean of the 5 per-network summaries (idnet.py v1); its channel output differs from the per-network path by a total variation of about 0.025 and from
the mean-posterior path by about 0.010.  Refits the channel as oid_stack.py
(all players, 3 seeds) on the single-network training summaries and compares the two test paths; reference: out-of-fold channel outputs on the training rows.
  python test_path.py OIDFILE(with test_f)"""
import sys, os
import numpy as np, pandas as pd, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); o = np.load(sys.argv[1]); idx = o['idx']; g = np.load('data_proc/v11/games.npz'); lab = g['label'][idx].astype(int); pl = g['player'][idx]; hd = g['hd'][idx].astype(np.float32); col = g['color'][idx].astype(np.float32)
X = np.c_[o['train'], hd, col].astype(np.float32); ok = o['train'][:, :10].sum(1) > .5; tk = o['test_key']; tt = pd.read_pickle('data_proc/test_feats/test_table.pkl').set_index('key').loc[list(tk)]; hc = np.c_[tt['hd'].values.astype(np.float32), tt['color'].values.astype(np.float32)]
prm = dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=.9, bagging_fraction=.5, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=1); PA = 0; PF = 0; PS = 0; PV = 0; nv = 0
for s_ in range(3):
    inner = np.isin(pl, np.random.default_rng(10 + s_).choice(np.unique(pl[ok]), int(.1 * len(np.unique(pl[ok]))), replace=False)); bst = lgb.train({**prm, 'seed': s_ + 1}, lgb.Dataset(X[ok & ~inner], lab[ok & ~inner]), 600, valid_sets=[lgb.Dataset(X[ok & inner], lab[ok & inner])], callbacks=[lgb.early_stopping(40, verbose=False)])
    PA = PA + bst.predict(np.c_[o['test'], hc].astype(np.float32)) / 3; pf = [bst.predict(np.c_[t_, hc].astype(np.float32)) for t_ in o['test_f']]; PF = PF + np.mean(pf, 0) / 3; PS = PS + pf[0] / 3
    if s_ == 0: v = ok & inner; PV = bst.predict(X[v]); cv = o['train'][v, 10]
ent = lambda P: -(P * np.log(P + 1e-12)).sum(1); ca = o['test'][:, 10]; cf = o['test_f'][:, :, 10]; pri = np.bincount(lab[ok], minlength=10) / ok.sum(); ev = lambda P: np.abs(np.log(P + 1e-9) - np.log(pri)).sum(1)
print(f'test games {len(tk)}; largest player posterior > 0.9: mean posterior of the networks {np.mean(ca > .9):.3f}; single networks {np.mean(cf > .9):.3f}; any network {np.mean((cf > .9).any(0)):.3f}; all networks {np.mean((cf > .9).all(0)):.3f}')
print('channel output (own-class posterior of a game): mean largest class probability / mean entropy / mean |evidence| summed over classes')
for nm, P, m in (('held-out training players (single network, the distribution the question models learned from)', PV, np.ones(len(PV), bool)), ('TEST, summary of the mean posterior (first build)', PA, np.ones(len(PA), bool)), ('TEST, per network then mean of the channel outputs', PF, np.ones(len(PF), bool)), ('TEST, one network only', PS, np.ones(len(PS), bool))):
    print(f'   {nm:95s} all games: {P.max(1).mean():.3f} / {ent(P).mean():.3f} / {ev(P).mean():.2f}')
m = cv > .9; print(f'   games with largest player posterior > 0.9: held-out training {PV[m].max(1).mean():.3f} / {ent(PV[m]).mean():.3f} / {ev(PV[m]).mean():.2f} (n {m.sum()})')
for nm, P, m in (('TEST mean-posterior path, games where the MEAN posterior > 0.9', PA, ca > .9), ('TEST per-network path, the same games', PF, ca > .9), ('TEST mean-posterior path, games where ANY network > 0.9', PA, (cf > .9).any(0)), ('TEST per-network path, the same games', PF, (cf > .9).any(0)), ('TEST one network, games where that network > 0.9', PS, cf[0] > .9)):
    print(f'   {nm:95s} {P[m].max(1).mean():.3f} / {ent(P[m]).mean():.3f} / {ev(P[m]).mean():.2f} (n {m.sum()})')
print(f'agreement of the two test paths: argmax equal {np.mean(PA.argmax(1) == PF.argmax(1)):.3f}; mean total variation {np.abs(PA - PF).sum(1).mean() / 2:.3f}')
np.savez('data_proc/exp/diag_test_path_t0.npz', key=tk, PA=PA, PF=PF, PS=PS)
