"""Build a submission from the 36 per-pipeline probability files with other family weights (no retraining), 2026-11-11.
Families: question GBMs (agg_gbmO / agg_gbmON), set models (qset / qsetN), multi-task set models (qsetM / qsetMN); groups D1(+D1b) : C3(+C3b) : C1 : F
= 2 : 1 : 1 : 1 as in experiments/chain_mt_sub.sh. d1qm = GBM .5 / set .25 / mt0 .25.
  python experiments/make_blend.py W_GBM W_SET W_MT0 OUT.csv        e.g.  0.25 0 0.75 submission_fstar.csv
Writes OUT.csv (row order of submission_qs.csv) and OUT_probs.npz, then compares with submission_d1qm.csv: answers changed (public / private / by size),
expected score difference under either posterior, answer distribution."""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import LEVELS, decide
wg, ws, wm, out = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]; tot = wg + ws + wm; wg, ws, wm = wg / tot, ws / tot, wm / tot
groups = [(['D1', 'D1b'], 2), (['C3', 'C3b'], 1), (['C1'], 1), (['F'], 1)]; gt = sum(g for _, g in groups)
def blend(fams):
    Q = 0
    for pres, wf in fams:
        if wf == 0: continue
        for tags, g in groups:
            for t in tags:
                for p in pres: z = np.load(f'submission_{p}{t}_probs.npz', allow_pickle=False); Q = Q + z['probs'] * (wf * g / gt / len(tags) / len(pres)); qid = z['qid']
    return qid, Q / Q.sum(1, keepdims=True)
F = lambda a, b, c: blend([(['agg_gbmO', 'agg_gbmON'], a), (['qset', 'qsetN'], b), (['qsetM', 'qsetMN'], c)])
qid, Q = F(wg, ws, wm); _, Q0 = F(.5, .25, .25)
ref = pd.read_csv('submission_qs.csv'); pred = dict(zip(qid, decide(Q))); assert set(ref.question_id) == set(pred); d = pd.DataFrame({'question_id': ref.question_id, 'pred_rank': [LEVELS[int(pred[q])] for q in ref.question_id]}); d.to_csv(out, index=False); np.savez(os.path.splitext(out)[0] + '_probs.npz', qid=qid, probs=Q)
old = pd.read_csv('submission_d1qm.csv').set_index('question_id').pred_rank.loc[qid].values; assert (np.array([LEVELS[int(i)] for i in decide(Q0)]) == old).all(), 'the d1qm form does not reproduce submission_d1qm.csv'
new = d.set_index('question_id').pred_rank.loc[qid].values; pub = np.array([str(q).startswith('pub_') for q in qid]); ch = new != old
T = pd.concat([pd.read_csv(f'tests/rank_prediction_test_{f}.csv', usecols=['question_id', 'num_games']) for f in ('public', 'private')]).set_index('question_id').num_games.loc[qid].values
K = len(LEVELS); Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.)); ix = {l: i for i, l in enumerate(LEVELS)}; a, b = np.array([ix[x] for x in new]), np.array([ix[x] for x in old])
print(f'wrote {out}: GBM {wg:.3f} / set {ws:.3f} / mt0 {wm:.3f}; answers changed vs d1qm: {ch.sum()} of {len(ch)} (public {(ch & pub).sum()}, private {(ch & ~pub).sum()}); by size', {int(n): int(ch[T == n].sum()) for n in (5, 10, 15, 20)})
for P, nm in ((Q, 'new posterior'), (Q0, 'd1qm posterior'), ((Q + Q0) / 2, 'mean of both')):
    g = (P * (S[:, a].T - S[:, b].T)).sum(1); print(f'  expected score difference under the {nm}: public {g[pub].sum() / pub.sum():+.4f} private {g[~pub].sum() / (~pub).sum():+.4f}')
print('  self-estimated score (own posterior): new public %.4f private %.4f | d1qm public %.4f private %.4f' % ((Q * S[:, a].T).sum(1)[pub].mean(), (Q * S[:, a].T).sum(1)[~pub].mean(), (Q0 * S[:, b].T).sum(1)[pub].mean(), (Q0 * S[:, b].T).sum(1)[~pub].mean()))
from collections import Counter
print('  changes:', dict(Counter(f'{x}->{y}' for x, y in zip(old[ch], new[ch])).most_common(12))); print('  answer distribution new', dict(Counter(new).most_common()), '\n                      d1qm', dict(Counter(old).most_common()))
