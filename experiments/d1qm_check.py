"""Checks of the multi-task candidate submission_d1qm.csv (experiments/chain_mt_sub.sh; PLAN 2026-11-07 16:10): the blend is rebuilt from
the per-pipeline probability files with the chain's weights (GBM family 1 - W, set family W split 1 - WM / WM between qset/qsetN and
qsetM/qsetMN, group weights 2/1/1/1 for D1/C3/C1/F) and must reproduce the CSV; then, against submission_d1q.csv (the last upload, 0.7502):
number of differing answers, expected public / private score difference under both posteriors, answer distribution, sharpness.
  python experiments/d1qm_check.py [W=0.5] [WM=0.5] [file=submission_d1qm.csv]"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from common import LEVELS, decide
from collections import Counter
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5; WM = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5; FILE = sys.argv[3] if len(sys.argv) > 3 else 'submission_d1qm.csv'
groups = [(['D1', 'D1b'], 2), (['C3', 'C3b'], 1), (['C1'], 1), (['F'], 1)]; tot = sum(g for _, g in groups)
def blend(fams):   # fams: list of (prefixes, family weight)
    Q = 0; n = 0
    for pres, wf in fams:
        for tags, g in groups:
            for t in tags:
                for p in pres:
                    z = np.load(f'submission_{p}{t}_probs.npz', allow_pickle=False); Q = Q + z['probs'] * (wf * g / tot / len(tags) / len(pres)); n += 1; qid = z['qid']
    return qid, Q / Q.sum(1, keepdims=True), n
qid, Qm, nm = blend([(['agg_gbmO', 'agg_gbmON'], 1 - W), (['qset', 'qsetN'], W * (1 - WM)), (['qsetM', 'qsetMN'], W * WM)])
_, Q1, n1 = blend([(['agg_gbmO', 'agg_gbmON'], .5), (['qset', 'qsetN'], .5)])
_, QM, _ = blend([(['qsetM', 'qsetMN'], 1.)]); _, QS, _ = blend([(['qset', 'qsetN'], 1.)]); _, QG, _ = blend([(['agg_gbmO', 'agg_gbmON'], 1.)])
print('files', nm, n1)
ref = pd.read_csv('submission_qs.csv')
def load(p):
    d = pd.read_csv(p); assert len(d) == 800 and d.question_id.is_unique and (d.question_id.values == ref.question_id.values).all() and d.pred_rank.isin(LEVELS).all(), p
    return d.set_index('question_id').pred_rank.loc[qid].values
lab = lambda Q: np.array([LEVELS[int(i)] for i in decide(Q)])
subs = {'d1qm': load(FILE), 'd1q': load('submission_d1q.csv'), 'd2q': load('submission_d2q.csv')}
print('reproduced: d1qm', (lab(Qm) == subs['d1qm']).mean(), 'd1q', (lab(Q1) == subs['d1q']).mean())
pub = np.array([str(q).startswith('pub_') for q in qid]); K = len(LEVELS); D = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(D == 0, 1., np.where(D == 1, np.exp(-1), 0.))
idx = {l: i for i, l in enumerate(LEVELS)}; num = lambda a: np.array([idx[x] for x in a])
def cmp(a, b, P, name):
    ia, ib = num(subs[a]), num(subs[b]); d = ia != ib; dp = d & pub
    g = (S[:, ia[dp]].T - S[:, ib[dp]].T); m = (P[dp] * g).sum(1); v = (P[dp] * g ** 2).sum(1) - m ** 2
    gq = (S[:, ia[d & ~pub]].T - S[:, ib[d & ~pub]].T); mq = (P[d & ~pub] * gq).sum(1)
    print(f'{a} vs {b}: {d.sum()} differ (public {dp.sum()} / private {(d & ~pub).sum()}); expected public diff ({name}) {m.sum() / 400:+.4f} +- {np.sqrt(v.sum()) / 400:.4f}; expected private diff {mq.sum() / 400:+.4f}; changes {dict(Counter(f"{x}->{y}" for x, y in zip(subs[b][d], subs[a][d])).most_common(8))}')
for P, name in ((Qm, 'posterior of d1qm'), (Q1, 'posterior of d1q'), ((Qm + Q1) / 2, 'mean of both')):
    cmp('d1qm', 'd1q', P, name)
cmp('d1qm', 'd2q', Qm, 'posterior of d1qm')
for k, Q in (('d1qm', Qm), ('d1q', Q1)):
    i = num(subs[k]); sc = (Qm * S[:, i].T).sum(1); print(f'self-estimate of {k} under the d1qm posterior: public {sc[pub].mean():.4f} private {sc[~pub].mean():.4f}')
print('answer distribution d1qm', dict(Counter(subs['d1qm']).most_common()), '\n                    d1q ', dict(Counter(subs['d1q']).most_common()))
ent = lambda Q: (-(Q * np.log(Q + 1e-12)).sum(1)).mean().round(4)
print('max prob mean: d1qm', Qm.max(1).mean().round(4), 'd1q', Q1.max(1).mean().round(4), '| entropy', ent(Qm), ent(Q1), '| families alone (agreement with d1qm answer): GBM', (lab(QG) == subs['d1qm']).mean().round(3), 'qset', (lab(QS) == subs['d1qm']).mean().round(3), 'qsetM', (lab(QM) == subs['d1qm']).mean().round(3))
print('qsetM vs qset family (test): mean |diff| of probs', np.abs(QM - QS).mean().round(4), '; same argmax', (QM.argmax(1) == QS.argmax(1)).mean().round(3), '; qsetM vs GBM same argmax', (QM.argmax(1) == QG.argmax(1)).mean().round(3), '; qset vs GBM', (QS.argmax(1) == QG.argmax(1)).mean().round(3))
