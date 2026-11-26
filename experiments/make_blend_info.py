"""Candidate submissions from the question models with the info features of E25 (2026-11-11; experiments/chain_info_sub.sh, chain_info_d2.sh, chain_info_sd.sh).
  python experiments/make_blend_info.py [OUT=submission_d1qi.csv] [GROUPS=D1:2,C3:1,C1:1,F:1] [GBM=agg_gbmI,agg_gbmIN] [SET=qsetI,qsetIN]
GROUPS = pipeline groups with their weights (D2, D1 and C3 have two test extractions each, files <tag> and <tag>b); families GBM .5 + set .5 (the d1q form).
The default call is submission_d1qi.csv: the groups and weights of submission_d1q.csv with the info models. The script first rebuilds submission_d1q.csv from the
models without info with the same code (assert), writes OUT and OUT_probs.npz, and compares OUT with submission_d1q.csv (and with submission_d1qi.csv if it exists):
answers changed (public / private / by size / by signed share of handicap-1 games), expected score differences, answer distribution."""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import LEVELS, decide
out = sys.argv[1] if len(sys.argv) > 1 else 'submission_d1qi.csv'; gs = sys.argv[2] if len(sys.argv) > 2 else 'D1:2,C3:1,C1:1,F:1'
gpre = (sys.argv[3] if len(sys.argv) > 3 else 'agg_gbmI,agg_gbmIN').split(','); spre = (sys.argv[4] if len(sys.argv) > 4 else 'qsetI,qsetIN').split(',')
TWO = ('D2', 'D1', 'C3'); parse = lambda g: [([n, n + 'b'] if n in TWO else [n], float(w)) for n, w in (x.split(':') for x in g.split(','))]
def blend(fams, groups):
    Q = 0; gt = sum(g for _, g in groups); qid = None
    for pres, wf in fams:
        for tags, g in groups:
            for t in tags:
                for p in pres:
                    z = np.load(f'submission_{p}{t}_probs.npz', allow_pickle=False); assert qid is None or (z['qid'] == qid).all(), f'submission_{p}{t}_probs.npz: other question order'; Q = Q + z['probs'] * (wf * g / gt / len(tags) / len(pres)); qid = z['qid']
    return qid, Q / Q.sum(1, keepdims=True)
qid, Q0 = blend([(['agg_gbmO', 'agg_gbmON'], .5), (['qset', 'qsetN'], .5)], parse('D1:2,C3:1,C1:1,F:1')); _, Q = blend([(gpre, .5), (spre, .5)], parse(gs))
old = pd.read_csv('submission_d1q.csv').set_index('question_id').pred_rank.loc[qid].values; assert (np.array([LEVELS[int(i)] for i in decide(Q0)]) == old).all(), 'the models without info do not reproduce submission_d1q.csv'
ref = pd.read_csv('submission_qs.csv'); pred = dict(zip(qid, decide(Q))); assert set(ref.question_id) == set(pred); d = pd.DataFrame({'question_id': ref.question_id, 'pred_rank': [LEVELS[int(pred[q])] for q in ref.question_id]}); d.to_csv(out, index=False); np.savez(os.path.splitext(out)[0] + '_probs.npz', qid=qid, probs=Q)
new = d.set_index('question_id').pred_rank.loc[qid].values; pub = np.array([str(q).startswith('pub_') for q in qid])
T = pd.concat([pd.read_csv(f'tests/rank_prediction_test_{f}.csv', usecols=['question_id', 'num_games']) for f in ('public', 'private')]).set_index('question_id').num_games.loc[qid].values
K = len(LEVELS); Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.)); ix = {l: i for i, l in enumerate(LEVELS)}; a = np.array([ix[x] for x in new])
print(f'wrote {out}: groups {gs}; GBM {gpre}; set {spre}; submission_d1q.csv reproduced from the models without info')
def cmp(name, oldv, Qo):
    b = np.array([ix[x] for x in oldv]); ch = a != b
    print(f'  vs {name}: answers changed {ch.sum()} of {len(ch)} (public {(ch & pub).sum()}, private {(ch & ~pub).sum()}); by size', {int(n): int(ch[T == n].sum()) for n in (5, 10, 15, 20)}, f'; up {int((a > b).sum())} down {int((a < b).sum())}; by 2+ classes {int((np.abs(a - b) >= 2).sum())}')
    if Qo is not None:
        for P, nm in ((Q, 'new posterior'), (Qo, f'{name} posterior'), ((Q + Qo) / 2, 'mean of both')):
            g = (P * (S[:, a].T - S[:, b].T)).sum(1); print(f'    expected score difference under the {nm}: public {g[pub].sum() / pub.sum():+.4f} private {g[~pub].sum() / (~pub).sum():+.4f}')
    return ch
ch = cmp('d1q', old, Q0)
if os.path.exists('submission_d1qi.csv') and os.path.abspath(out) != os.path.abspath('submission_d1qi.csv'):
    zi = np.load('submission_d1qi_probs.npz'); assert (zi['qid'] == qid).all(); cmp('d1qi', pd.read_csv('submission_d1qi.csv').set_index('question_id').pred_rank.loc[qid].values, zi['probs'])
tt = pd.read_pickle('data_proc/test_feats/test_table.pkl'); q_ = tt['key'].astype(str).str.split('#').str[0]; hs = np.where(tt['hd'].values == 1, np.where(tt['color'].values.astype(int) == 0, 1., -1.), 0.); sh = pd.Series(hs).groupby(q_.values).mean().loc[qid].values
for lo, hi, nm in ((-1.01, -.3, 'mostly White handicap-1'), (-.3, -.05, 'some White handicap-1'), (-.05, .05, 'even games only / balanced'), (.05, .3, 'some Black handicap-1'), (.3, 1.01, 'mostly Black handicap-1')):
    m = (sh > lo) & (sh <= hi); print(f'  signed handicap-1 share ({lo:+.2f}, {hi:+.2f}] {nm}: {m.sum()} questions, changed vs d1q {ch[m].sum()}, mean change of the posterior mean {((Q - Q0) * np.arange(K)).sum(1)[m].mean():+.3f}')
print('  self-estimated score (own posterior): new public %.4f private %.4f | d1q public %.4f private %.4f' % ((Q * S[:, a].T).sum(1)[pub].mean(), (Q * S[:, a].T).sum(1)[~pub].mean(), (Q0 * S[:, [ix[x] for x in old]].T).sum(1)[pub].mean(), (Q0 * S[:, [ix[x] for x in old]].T).sum(1)[~pub].mean()))
from collections import Counter
print('  answer distribution new', dict(Counter(new).most_common()), '\n                      d1q', dict(Counter(old).most_common()))
