"""Label-free comparison of the public and the private test split for one submission (2026-11-17). Expectations and fault finding only - never used to
choose or tune anything. Per question: size, colour, handicap-1 share, game length, share of opponents identified (fused identity posterior > .5 / > .9),
largest posterior, posterior mean rank, and the expected score of the submitted answers under the file's own posterior (with the sampling sd of a
400-question score around that expectation).
  python -I experiments/diag_1117/split_compare.py [SUBMISSION] [OIDFILE]     (defaults submission_d1qu2, data_proc/exp/idnet/oid_t25nbm12.npz)"""
import sys
import numpy as np, pandas as pd
SUB = sys.argv[1] if len(sys.argv) > 1 else 'submission_d1qu2'; OID = sys.argv[2] if len(sys.argv) > 2 else 'data_proc/exp/idnet/oid_t25nbm12.npz'
C = 'D C B A 1D 2D 3D 4D 5D 6D'.split(); E1 = np.exp(-1)
t = pd.read_pickle('data_proc/test_feats/test_table.pkl'); t['q'] = t['key'].str.split('#').str[0]; t['split'] = np.where(t['q'].str.startswith('pub'), 'public', 'private')
o = np.load(OID); t['conf'] = pd.Series(o['test'][:, 10], index=o['test_key']).reindex(t['key']).values
z = np.load(f'{SUB}_probs.npz'); P = pd.DataFrame(z['probs'], index=z['qid']); sub = pd.read_csv(f'{SUB}.csv').set_index('question_id')
g = t.groupby('q').agg(split=('split', 'first'), n=('key', 'size'), col=('color', 'mean'), hd1=('hd', lambda x: (x == 1).mean()), mv=('n_moves', 'mean'),
                       idf=('conf', lambda x: (x > .5).mean()), id9=('conf', lambda x: (x > .9).mean()), nid=('conf', lambda x: (x > .5).sum()))
p = P.loc[g.index].values; a = np.array([C.index(s) for s in sub.loc[g.index, 'pred_rank']]); K = np.arange(10)[None, :]
S = np.where(K == a[:, None], 1, np.where(np.abs(K - a[:, None]) == 1, E1, 0)); g['exp'] = (p * S).sum(1); g['maxp'] = p.max(1); g['erank'] = (p * np.arange(10)).sum(1); g['ans'] = a
print(f'{SUB}: label-free comparison of the two splits, per question')
for c, lab in (('n', 'games per question'), ('col', 'share of White questions'), ('hd1', 'handicap-1 share'), ('mv', 'moves per game'), ('idf', 'share of opponents identified > .5'),
               ('id9', 'share > .9'), ('nid', 'identified games per question'), ('maxp', 'largest posterior'), ('erank', 'posterior mean rank (0=D..9=6D)'), ('exp', 'expected score under own posterior')):
    x, y = g[g.split == 'public'][c], g[g.split == 'private'][c]; se = np.sqrt(x.var() / len(x) + y.var() / len(y))
    print(f'  {lab:38s} public {x.mean():.4f}  private {y.mean():.4f}  diff {x.mean() - y.mean():+.4f} (se {se:.4f}, z {(x.mean() - y.mean()) / se:+.1f})')
print('expected score by size:'); print(g.groupby(['n', 'split'])['exp'].mean().unstack().round(4))
print('answers:'); print(pd.crosstab(g['ans'].map(dict(enumerate(C))), g['split']).reindex(C))
for s in ('public', 'private'):
    m = (g.split == s).values; v = (p[m] * S[m] ** 2).sum(1) - (p[m] * S[m]).sum(1) ** 2; print(f'{s}: sd of the realised score around its expectation {np.sqrt(v.sum()) / m.sum():.4f}')
