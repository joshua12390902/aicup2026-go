"""Label-free: the self-estimated gain of a production channel build over the no-channel models, per pipeline group and for the blend - the statistic that equals
the realised gain in the harness (experiments/diag_1115/selfest_gain.py: ratio 1.00 for t2 + profiles, 0.94 for t0). Harness values for one group: +0.040 (t2 + profiles),
+0.027 (t0); changed answers 0.219 / 0.184; mean largest class probability 0.677 (0.658) with against 0.624 without.
  python selfest_prod.py PFX [PFX ...]        (Y = t0 build, Z = t2 + profiles build)"""
import os, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
K = 10; Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.))
def fam(pres, tags):
    Q = 0; qid = None
    for t in tags:
        for p in pres:
            z = np.load(f'submission_{p}{t}_probs.npz'); assert qid is None or (z['qid'] == qid).all(); qid = z['qid']; Q = Q + z['probs'] / len(tags) / len(pres)
    return qid, Q
def two(g, s, tags): qid, a = fam(g, tags); _, b = fam(s, tags); Q = (a + b) / 2; return qid, Q / Q.sum(1, keepdims=True)
T = pd.concat([pd.read_csv(f'tests/rank_prediction_test_{f}.csv', usecols=['question_id', 'num_games']) for f in ('public', 'private')]).set_index('question_id').num_games
def rep(name, qid, Q, Q0):
    a, b = decide(Q), decide(Q0); n = np.arange(len(a)); ES = Q @ S; mar = ES[n, a] - ES[n, b]; ch = a != b; pub = np.array([str(q).startswith('pub_') for q in qid]); ng = T.loc[qid].values
    print(f'   {name:9s} self-estimated gain {mar.mean():+.4f} (public {mar[pub].mean():+.4f} private {mar[~pub].mean():+.4f}; by size ' + ' '.join(f'n{k} {mar[ng == k].mean():+.4f}' for k in (5, 10, 15, 20)) + f') | changed {ch.mean():.3f}, per change {mar[ch].mean():+.3f} | largest class probability {Q.max(1).mean():.3f} / {Q0.max(1).mean():.3f} | self-estimated level {ES[n, a].mean():.4f} / {(Q0 @ S)[n, b].mean():.4f}')
    return mar
for pfx in sys.argv[1:]:
    print(f'build {pfx}:'); G, Sx = [f'agg_gbm{pfx}', f'agg_gbm{pfx}N'], [f'qset{pfx}', f'qset{pfx}N']; G0, S0 = ['agg_gbmO', 'agg_gbmON'], ['qset', 'qsetN']
    for tags in (['D1'], ['D1b'], ['C3'], ['C3b'], ['C1'], ['F']):
        qid, Q = two(G, Sx, tags); _, Q0 = two(G0, S0, tags); rep('+'.join(tags), qid, Q, Q0)
    for nm, pr, pr0 in (('GBM D1', G, G0), ('set D1', Sx, S0)):
        qid, Q = fam(pr, ['D1']); _, Q0 = fam(pr0, ['D1']); rep(nm, qid, Q, Q0)
    z = np.load(f'submission_d1q{pfx.lower()}_probs.npz'); qid = z['qid']; grp = [(['D1', 'D1b'], 2), (['C3', 'C3b'], 1), (['C1'], 1), (['F'], 1)]; Q0 = 0
    for tags, w in grp: q2, q0 = two(G0, S0, tags); assert (q2 == qid).all(); Q0 = Q0 + q0 * w / 5
    rep('blend', qid, z['probs'], Q0 / Q0.sum(1, keepdims=True))
