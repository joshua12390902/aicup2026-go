import sys, os, json
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from common import LEVELS, decide
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
fam = ['agg_gbmO', 'agg_gbmON', 'qset', 'qsetN']
def blend(groups):   # groups: list of (list of tags, group weight); families 0.5 each
    Q = 0; tot = sum(w for _, w in groups); n = 0
    for f in fam:
        for tags, w in groups:
            for t in tags:
                z = np.load(f'submission_{f}{t}_probs.npz', allow_pickle=False); Q = Q + z['probs'] * (0.25 * w / tot / len(tags)); n += 1; qid = z['qid']
    return qid, Q / Q.sum(1, keepdims=True), n
qid, Q2, n2 = blend([(['D2', 'D2b'], 2), (['D1', 'D1b'], 1), (['C3', 'C3b'], 1), (['C1'], 1), (['F'], 1)])
_, Q1, n1 = blend([(['D1', 'D1b'], 2), (['C3', 'C3b'], 1), (['C1'], 1), (['F'], 1)])
_, Q0, n0 = blend([(['C3', 'C3b'], 2), (['C1'], 1), (['F'], 1)])
print('files', n2, n1, n0)
sample = pd.read_csv('tests/sample_submission_rank.csv') if os.path.exists('tests/sample_submission_rank.csv') else None
ref = pd.read_csv('submission_qs.csv')
def load(p):
    d = pd.read_csv(p); assert len(d) == 800 and d.question_id.is_unique and (d.question_id.values == ref.question_id.values).all() and d.pred_rank.isin(LEVELS).all(), p
    if sample is not None: assert set(d.question_id) == set(sample.iloc[:, 0]), p
    return d.set_index('question_id').pred_rank.loc[qid].values
lab = lambda Q: np.array([LEVELS[int(i)] for i in decide(Q)])
subs = {k: load(f'submission_{k}.csv') for k in ('qs', 'd1q', 'd2q', 'd2q_uniform', 'd2')}
print('reproduced: d2q', (lab(Q2) == subs['d2q']).mean(), 'd1q', (lab(Q1) == subs['d1q']).mean(), 'qs', (lab(Q0) == subs['qs']).mean())
pub = np.array([str(q).startswith('pub_') for q in qid]); K = len(LEVELS); D = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(D == 0, 1., np.where(D == 1, np.exp(-1), 0.))
idx = {l: i for i, l in enumerate(LEVELS)}; num = lambda a: np.array([idx[x] for x in a])
def cmp(a, b, P, name):
    ia, ib = num(subs[a]), num(subs[b]); d = ia != ib; dp = d & pub
    g = (S[:, ia[dp]].T - S[:, ib[dp]].T); m = (P[dp] * g).sum(1); v = (P[dp] * g ** 2).sum(1) - m ** 2
    gq = (S[:, ia[d & ~pub]].T - S[:, ib[d & ~pub]].T); mq = (P[d & ~pub] * gq).sum(1)
    from collections import Counter
    print(f'{a} vs {b}: {d.sum()} differ (public {dp.sum()} / private {(d & ~pub).sum()}); expected public diff ({name}) {m.sum() / 400:+.4f} +- {np.sqrt(v.sum()) / 400:.4f}; expected private diff {mq.sum() / 400:+.4f}; public changes {dict(Counter((subs[b][i], subs[a][i]) for i in np.flatnonzero(dp)))}')
Pm = (Q1 + Q2) / 2
for P, name in ((Q2, 'posterior of d2q'), (Q1, 'posterior of d1q'), (Pm, 'mean of both')):
    cmp('d2q', 'd1q', P, name)
cmp('d2q', 'qs', Q2, 'posterior of d2q'); cmp('d1q', 'qs', Q2, 'posterior of d2q'); cmp('d2', 'd2q', Q2, 'posterior of d2q'); cmp('d2q_uniform', 'd2q', Q2, 'posterior of d2q')
for k, Q in (('d2q', Q2), ('d1q', Q1), ('qs', Q0)):
    i = num(subs[k]); e = Q2[np.arange(800), :] @ np.eye(K); sc = (Q2 * S[:, i].T).sum(1); print(f'self-estimate of {k} under the d2q posterior: public {sc[pub].mean():.4f} private {sc[~pub].mean():.4f}')
from collections import Counter
print('d2q distribution', dict(Counter(subs['d2q']).most_common()))
print('max prob mean: d2q', Q2.max(1).mean().round(4), 'd1q', Q1.max(1).mean().round(4), 'qs', Q0.max(1).mean().round(4), '| entropy', (-(Q2 * np.log(Q2 + 1e-12)).sum(1)).mean().round(4), (-(Q1 * np.log(Q1 + 1e-12)).sum(1)).mean().round(4), (-(Q0 * np.log(Q0 + 1e-12)).sum(1)).mean().round(4))
