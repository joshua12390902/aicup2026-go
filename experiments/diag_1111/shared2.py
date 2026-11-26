"""Is the shared game-level component (target-only vs opponent-only evidence moving together within a player) real or a shrinkage artefact?
(a) by class of the player; (b) with raw, unshrunk statistics (human-SL MLE rank of each side, point loss, policy log-prob) instead of stacker posteriors."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_q as H
D = H.load('C3'); T = D['T']; z = D['z']; zc = D['zc']; y = z['label'].astype(int); pl = z['player']; fold = z['fold']; key = z['key'].astype(int)
zt = np.load('runs/cv_ABC3tonly0/oof.npz')
hd = np.nan_to_num(T['hd'].values.astype(float)); ok = hd == 0
pr = np.stack([np.bincount(y[fold != f], minlength=10) / (fold != f).sum() for f in range(5)])
def scal(zz):
    E = np.log(zz['probs'] + 1e-9) - np.log(pr[fold]); x = np.zeros(len(y))
    for f in range(5):
        tr = (fold != f) & ok; A_ = np.c_[E[tr], np.ones(tr.sum())]; w = np.linalg.solve(A_.T @ A_ + 1e-3 * np.eye(11), A_.T @ y[tr]); x[fold == f] = np.c_[E[fold == f], np.ones((fold == f).sum())] @ w
    return x
pairs = {'stacker scalars (target-only, opp-only)': (scal(zt), scal(zc))}
for a, b in (('x_mle', 'y_mle'), ('t_postmean_exp_rank', 'o_postmean_exp_rank'), ('t_lhd_last_first', 'o_lhd_last_first'), ('t_ll_mean', 'o_ll_mean'), ('t_lp_mean', 'o_lp_mean'), ('t_top1', 'o_top1')):
    if a in T and b in T: pairs[f'{a} / {b}'] = (T[a].values.astype(float), T[b].values.astype(float))
for name, (a, b) in pairs.items():
    s = ok & np.isfinite(a) & np.isfinite(b); df = pd.DataFrame(dict(p=pl[s], y=y[s], a=a[s], b=b[s])); df['n'] = df.groupby('p').a.transform('size'); df = df[df.n >= 8].copy()
    gm = df.groupby('p').agg(a=('a', 'mean'), b=('b', 'mean'), y=('y', 'first')); ba = np.polyfit(gm.y, gm.a, 1)[0]; bb = np.polyfit(gm.y, gm.b, 1)[0]
    f = np.sqrt(df.n / (df.n - 1)); df['ra'] = (df.a - df.groupby('p').a.transform('mean')) / ba * f; df['rb'] = (df.b - df.groupby('p').b.transform('mean')) / bb * f
    c = np.cov(df.ra, df.rb); print(f'\n{name}: n {len(df)}  within-player var {c[0, 0]:.2f} / {c[1, 1]:.2f}  cov {c[0, 1]:+.2f}  corr {c[0, 1] / np.sqrt(c[0, 0] * c[1, 1]):+.3f}')
    print('   by class: ' + '  '.join(f'{k}:{np.cov(t.ra, t.rb)[0, 1]:+.2f}({np.corrcoef(t.ra, t.rb)[0, 1]:+.2f})' for k, t in df.groupby('y')))
