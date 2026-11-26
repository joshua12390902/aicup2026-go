"""Consistency of the harness with the public leaderboard, second round (2026-11-12): the three files uploaded on 2026-11-12 against submission_d1q.csv.
  d1q 0.7502214 | d1qm 0.7423199 | m75 0.7330972 | d1qi 0.7432396 | d2qi 0.7429805 | d2qis 0.7404805
For each pair (new, old): public answers that differ, realised public difference, the difference expected under the mean of the two posteriors, the sampling sd of
the public difference (per-question variance of the score difference under that posterior) and z. Also the overlap of the changed public questions between the pairs
that share submission_d1q.csv as reference. No test labels are involved: only the public scores returned for the uploads.   python experiments/lb_consistency2.py"""
import os, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import LEVELS, decide
K = len(LEVELS); ix = {l: i for i, l in enumerate(LEVELS)}; Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.))
def blend(fams, groups):
    Q = 0; gt = sum(g for _, g in groups)
    for pres, wf in fams:
        for tags, g in groups:
            for t in tags:
                for p in pres: z = np.load(f'submission_{p}{t}_probs.npz'); Q = Q + z['probs'] * (wf * g / gt / len(tags) / len(pres)); qid = z['qid']
    return qid, Q / Q.sum(1, keepdims=True)
G0 = [(['D1', 'D1b'], 2), (['C3', 'C3b'], 1), (['C1'], 1), (['F'], 1)]; gb, st, mt = ['agg_gbmO', 'agg_gbmON'], ['qset', 'qsetN'], ['qsetM', 'qsetMN']
qid, Pd1q = blend([(gb, .5), (st, .5)], G0); _, Pd1qm = blend([(gb, .5), (st, .25), (mt, .25)], G0); _, Pm75 = blend([(gb, .25), (mt, .75)], G0)
P = {'d1q': Pd1q, 'd1qm': Pd1qm, 'm75': Pm75}
for n in ('d1qi', 'd2qi', 'd2qis'): z = np.load(f'submission_{n}_probs.npz'); assert (z['qid'] == qid).all(); P[n] = z['probs']
SC = {'d1q': 0.7502214, 'd1qm': 0.7423199, 'm75': 0.7330972, 'd1qi': 0.7432396, 'd2qi': 0.7429805, 'd2qis': 0.7404805}
A = {k: decide(v) for k, v in P.items()}; pub = np.array([str(q).startswith('pub_') for q in qid])
for k in ('d1q', 'd1qm', 'd1qi', 'd2qi', 'd2qis'):   # the files on disk are the uploaded ones
    f = {'d1q': 'submission_d1q.csv', 'd1qm': 'submission_d1qm.csv', 'd1qi': 'submission_d1qi.csv', 'd2qi': 'submission_d2qi.csv', 'd2qis': 'submission_d2qis.csv'}[k]; a = pd.read_csv(f).set_index('question_id').pred_rank.loc[qid].map(ix).values; assert (a == A[k]).all(), k
print('pair (new - old): public answers changed | realised public difference (in questions x 400) | expected under the mean posterior | sampling sd | z vs expected | z vs 0')
ch = {}
for a, b in (('d1qm', 'd1q'), ('m75', 'd1qm'), ('d1qi', 'd1q'), ('d2qi', 'd1qi'), ('d2qis', 'd2qi'), ('d2qi', 'd1q'), ('d2qis', 'd1q'), ('m75', 'd1q')):
    Pm = (P[a] + P[b]) / 2; d = S[:, A[a]].T - S[:, A[b]].T; e = (Pm * d).sum(1); v = (Pm * d ** 2).sum(1) - e ** 2; m = pub & (A[a] != A[b]); ch[(a, b)] = m
    real = SC[a] - SC[b]; ex = e[pub].sum() / pub.sum(); sd = np.sqrt(v[pub].sum()) / pub.sum()
    ea = (P[a] * d).sum(1)[pub].sum() / pub.sum(); eb = (P[b] * d).sum(1)[pub].sum() / pub.sum()
    print(f'  {a:6s} - {b:5s}: {m.sum():3d} | {real:+.4f} ({real * 400:+.2f}) | {ex:+.4f} (own posteriors {ea:+.4f} / {eb:+.4f}) | {sd:.4f} | {(real - ex) / sd:+.2f} | {real / sd:+.2f}')
print('overlap of the changed public questions between pairs that share d1q as the reference:')
for x, y in ((('d1qm', 'd1q'), ('d1qi', 'd1q')), (('d1qm', 'd1q'), ('d2qis', 'd1q')), (('d1qi', 'd1q'), ('d2qis', 'd1q')), (('m75', 'd1q'), ('d2qis', 'd1q'))):
    print(f'  {x[0]} vs d1q ({ch[x].sum()}) and {y[0]} vs d1q ({ch[y].sum()}): {int((ch[x] & ch[y]).sum())} questions in common')
print('mean of the six scored files with similar models:', np.mean(list(SC.values())).round(4), '| sd', np.std(list(SC.values())).round(4))
