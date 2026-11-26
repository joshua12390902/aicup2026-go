"""Label = mode of the player's single-game ranks (organisers' README). If the rank at game time varies slowly and the file order is chronological,
the opponent-side evidence (a different opponent every game, same rank as the player at that time) must be autocorrelated along the file order.
Lag-k autocorrelation of within-player residuals, games sorted by key (= row order of the training CSV), for the D2 tables (40 games per player)."""
import os, sys, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import harness_q as H
TAG = sys.argv[1] if len(sys.argv) > 1 else 'D2'
D = H.load(TAG); T = D['T']; z = D['z']; zc = D['zc']; y = z['label'].astype(int); pl = z['player']; fold = z['fold']; key = z['key'].astype(int)
hd = np.nan_to_num(T['hd'].values.astype(float)); ok = hd < 2
pr = np.stack([np.bincount(y[fold != f], minlength=10) / (fold != f).sum() for f in range(5)])
def scal(zz):
    E = np.log(zz['probs'] + 1e-9) - np.log(pr[fold]); x = np.zeros(len(y))
    for f in range(5):
        tr = (fold != f) & ok; A_ = np.c_[E[tr], np.ones(tr.sum())]; w = np.linalg.solve(A_.T @ A_ + 1e-3 * np.eye(11), A_.T @ y[tr]); x[fold == f] = np.c_[E[fold == f], np.ones((fold == f).sum())] @ w
    return x
df = pd.DataFrame(dict(p=pl, y=y, key=key, f=scal(z), o=scal(zc), hd=hd, wr=(np.nan_to_num(T['g_final_wr_target'].values.astype(float)) > .5).astype(float), nm=T['n_moves'].values.astype(float)))[ok]
df['n'] = df.groupby('p').f.transform('size'); df = df[df.n >= 20].sort_values(['p', 'key']).copy()
for c in ('f', 'o', 'wr', 'nm'): df['r' + c] = df[c] - df.groupby('p')[c].transform('mean')
print(TAG, 'players', df.p.nunique(), 'games', len(df), 'median games/player', df.groupby('p').size().median())
gap = df.groupby('p').key.diff(); print('key gap between consecutive sampled games of a player: median', gap.median(), 'q90', gap.quantile(.9))
def ac(col, lag):
    a = df[col].values; b = df.groupby('p')[col].shift(-lag).values; m = np.isfinite(b); n_ = df.n.values[m]
    # within-player demeaning biases the autocorrelation by about -1/(n-1); report raw and corrected
    c = np.corrcoef(a[m], b[m])[0, 1]; return c, c + (1 / (n_ - 1)).mean()
for col, name in (('ro', 'opponent-side evidence'), ('rf', 'full per-game evidence'), ('rwr', 'win/loss'), ('rnm', 'game length')):
    print(f'{name:26s} ' + '  '.join(f'lag{k}: {ac(col, k)[1]:+.4f}' for k in (1, 2, 3, 5, 10, 20)))
# permutation reference: shuffle the order inside each player
r = np.random.default_rng(0); df2 = df.copy(); df2['key'] = df2.groupby('p').key.transform(lambda v: r.permutation(v.values)); df2 = df2.sort_values(['p', 'key'])
a = df2['ro'].values; b = df2.groupby('p')['ro'].shift(-1).values; m = np.isfinite(b); print(f'shuffled order, opponent-side lag1 (corrected): {np.corrcoef(a[m], b[m])[0, 1] + (1 / (df2.n.values[m] - 1)).mean():+.4f}   (se about {1 / np.sqrt(m.sum()):.4f})')
# first half vs second half of the file order: do the two halves differ by more than chance? variance of (mean first half - mean second half)
h = df.assign(half=(df.groupby('p').cumcount() >= df.n // 2).astype(int)).groupby(['p', 'half']).agg(o=('o', 'mean'), f=('f', 'mean'), k=('o', 'size')).unstack()
for c in ('o', 'f'):
    d = h[c][0] - h[c][1]; wv = (df['r' + c] ** 2).mean(); exp = (wv * (1 / h['k'][0] + 1 / h['k'][1])).mean(); print(f'{c}: var(first-half mean - second-half mean) {d.var():.4f} vs expected from independent games {exp:.4f}  ratio {d.var() / exp:.3f}  mean diff {d.mean():+.4f}')
