"""Label-free transfer check of a fitted opponent-identity CHANNEL (the output of experiments/oid_stack.py, not the identity network): how sharp is the channel's
class posterior on the TEST games compared with the training games (out-of-fold by player), the training games reweighted to the test's handicap x colour mix.
Sharpness = the information the posterior claims about the class, KL(posterior || prior) in nats, and the largest class probability. A channel that is sharper in
training than on the test (ratio < 1) carries less on the test than the harness measured; compare the ratios of two channels before trusting a harness difference.
  python chan_transfer.py TAG [TAG ...]         (data_proc/exp/idnet/oidstack_<TAG>.npz)"""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); g = np.load('data_proc/v11/games.npz'); r = np.random.default_rng(0); tt0 = pd.read_pickle('data_proc/test_feats/test_table.pkl').set_index('key')
kl = lambda P, pr: (P * (np.log(P + 1e-12) - np.log(pr))).sum(1)
for tag in sys.argv[1:]:
    c = np.load(f'data_proc/exp/idnet/oidstack_{tag}.npz'); idx = c['idx']; ok = c['ok']; P = c['oof'].astype(np.float64)[ok]; hd = g['hd'][idx][ok].astype(int); col = g['color'][idx][ok].astype(int); pr = c['prior_all']
    tk = pd.Series(c['test_key'].astype(str)); tt = tt0.loc[list(tk)]; th = tt['hd'].values.astype(int); tc = tt['color'].values.astype(int); q = tk.str.split('#').str[0].values; qs, qi = np.unique(q, return_inverse=True); nq = np.bincount(qi)
    TF = c['test_f'].astype(np.float64) if 'test_f' in c.files else c['test'].astype(np.float64)[None]; cell = hd * 2 + col; cell_t = th * 2 + tc; w = np.bincount(cell_t, minlength=4) / len(cell_t); out = []
    for name, fn in (('KL to the prior (nats)', lambda X: kl(X, pr)), ('largest class probability', lambda X: X.max(1)), ('share with largest class probability > 0.5', lambda X: (X.max(1) > .5).astype(float))):
        a = fn(P); tr = float(sum(w[k] * a[cell == k].mean() for k in range(4))); b = np.mean([fn(x) for x in TF], 0); te = float(b.mean()); sq = np.bincount(qi, weights=b)
        bs = [(lambda ii: sq[ii].sum() / nq[ii].sum())(r.integers(0, len(qs), len(qs))) / tr for _ in range(1000)]
        out.append(f'{name}: training {tr:.4f} (test mix) vs test {te:.4f}, ratio {te / tr:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]; averaged posterior of the networks on test {float(fn(TF.mean(0)).mean()):.4f}')
    print(f'{tag} ({int(ok.sum())} training games out-of-fold, {TF.shape[0]} network(s) on {TF.shape[1]} test games):'); [print('   ' + l) for l in out]
    print(f'   class marginal: training {np.round(P.mean(0), 3)} | test {np.round(TF.mean((0, 1)), 3)}')
