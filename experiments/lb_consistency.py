"""Consistency check of the harness against the public leaderboard for the three scored blends (2026-11-11):
d1q (GBM .5 + set .5, 0.7502214), d1qm (GBM .5 + set .25 + mt0 .25, 0.7423199), m75 (GBM .25 + mt0 .75, 0.7330972).
For each pair: number of public answers that differ, the realised public difference, the difference each blend's own posterior expected, and the
sampling sd of the public difference (per-question variance of the score difference under the mean posterior) -> z of realised vs expected.
Also where the changed answers sit (question size, win share, target-opponent gap) and how the three production families answer the test.
No test labels are involved: only the three public scores that were returned for uploads.
Needs data_proc/exp/diag_testQ.pkl, a per-question table of the test questions built interactively on 2026-11-11 that was not kept,
so this script cannot be rerun as it stands; its results are recorded in REPORT.md and PLAN.md (development records).
  python experiments/lb_consistency.py"""
import os, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import LEVELS, decide
groups = [(['D1', 'D1b'], 2), (['C3', 'C3b'], 1), (['C1'], 1), (['F'], 1)]; gt = 5
def blend(fams):
    Q = 0
    for pres, wf in fams:
        if wf == 0: continue
        for tags, g in groups:
            for t in tags:
                for p in pres: z = np.load(f'submission_{p}{t}_probs.npz', allow_pickle=False); Q = Q + z['probs'] * (wf * g / gt / len(tags) / len(pres)); qid = z['qid']
    return qid, Q / Q.sum(1, keepdims=True)
F = lambda a, b, c: blend([(['agg_gbmO', 'agg_gbmON'], a), (['qset', 'qsetN'], b), (['qsetM', 'qsetMN'], c)])
qid, PG = F(1, 0, 0); _, PS = F(0, 1, 0); _, PM = F(0, 0, 1)
B = {'d1q': .5 * PG + .5 * PS, 'd1qm': .5 * PG + .25 * PS + .25 * PM, 'm75': .25 * PG + .75 * PM}; pub_score = {'d1q': 0.7502214, 'd1qm': 0.7423199, 'm75': 0.7330972}
files = {'d1q': 'submission_d1q.csv', 'd1qm': 'submission_d1qm.csv', 'm75': 'submission_m75.csv'}; ix = {l: i for i, l in enumerate(LEVELS)}
A = {k: np.array([ix[x] for x in pd.read_csv(f).set_index('question_id').pred_rank.loc[qid].values]) for k, f in files.items()}
for k in B: assert (decide(B[k]) == A[k]).all(), k
pub = np.array([str(q).startswith('pub_') for q in qid]); K = 10; Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.))
print('pairs: answers that differ (public / private), realised public difference, expected under each posterior, sampling sd, z')
for a, b in (('d1qm', 'd1q'), ('m75', 'd1qm'), ('m75', 'd1q')):
    ch = A[a] != A[b]; g = S[:, A[a]].T - S[:, A[b]].T; real = pub_score[a] - pub_score[b]; out = []
    for nm, P in ((a, B[a]), (b, B[b]), ('mean', (B[a] + B[b]) / 2), ('3 families equal', (PG + PS + PM) / 3)):
        mu = (P * g).sum(1); v = (P * g ** 2).sum(1) - mu ** 2; e = mu[pub].sum() / pub.sum(); sd = np.sqrt(v[pub].sum()) / pub.sum(); out.append(f'{nm}: expected {e:+.4f} sd {sd:.4f} z {(real - e) / sd:+.2f}')
    print(f'  {a} - {b}: {(ch & pub).sum()} / {(ch & ~pub).sum()} differ; realised {real:+.4f} = {real * pub.sum():+.2f} points | ' + ' | '.join(out))
# where do the changed answers sit?
Q = pd.read_pickle('data_proc/exp/diag_testQ.pkl'); X = pd.read_pickle('data_proc/test_feats/test_table.pkl'); Q['qid'] = sorted(X.key.astype(str).str.split('#').str[0].unique()); Q = Q.set_index('qid').loc[qid].reset_index()
dom = (Q.win >= .8) & (Q.gap0 > 1.5); ext = Q.gap0.abs() > 2
for a, b in (('d1qm', 'd1q'), ('m75', 'd1qm'), ('m75', 'd1q')):
    ch = A[a] != A[b]; print(f'  {a} vs {b}: changed public questions by size', {n: int((ch & pub & (Q.n.values == n)).sum()) for n in (5, 10, 15, 20)}, '| share with wins >= 80% and gap0 > 1.5:', round(float(dom[ch & pub].mean()), 3), f'(all public {dom[pub].mean():.3f})', '| |gap0| > 2:', round(float(ext[ch & pub].mean()), 3), f'({ext[pub].mean():.3f})', '| mean class change', round(float((A[a] - A[b])[ch & pub].mean()), 2))
E = lambda P: P @ np.arange(10); eg, es, em = E(PG), E(PS), E(PM); ag, as_, am = decide(PG), decide(PS), decide(PM)
print('families on the test: same answer GBM/set %.3f GBM/mt0 %.3f set/mt0 %.3f | mean expected class GBM %.3f set %.3f mt0 %.3f | mean max prob GBM %.3f set %.3f mt0 %.3f | entropy %.3f %.3f %.3f' % ((ag == as_).mean(), (ag == am).mean(), (as_ == am).mean(), eg.mean(), es.mean(), em.mean(), PG.max(1).mean(), PS.max(1).mean(), PM.max(1).mean(), *(-(P * np.log(P + 1e-12)).sum(1).mean() for P in (PG, PS, PM))))
for nm, m in (('all wins>=80% & gap0>1.5', dom.values), ('normal (wins 30-70%, |gap0|<=1.5)', ((Q.win >= .3) & (Q.win <= .7) & (Q.gap0.abs() <= 1.5)).values), ('target level > 2 (very strong play)', (Q.tm > 2).values), ('size 5', Q.n.values == 5), ('size 20', Q.n.values == 20)):
    print(f'  {nm:36s} n {m.sum():4d} | same answer GBM/mt0 {(ag == am)[m].mean():.3f} set/mt0 {(as_ == am)[m].mean():.3f} GBM/set {(ag == as_)[m].mean():.3f} | mean expected class GBM {eg[m].mean():.2f} set {es[m].mean():.2f} mt0 {em[m].mean():.2f} | self-estimated score GBM {(PG * S[:, ag].T).sum(1)[m].mean():.3f} set {(PS * S[:, as_].T).sum(1)[m].mean():.3f} mt0 {(PM * S[:, am].T).sum(1)[m].mean():.3f}')
np.savez('data_proc/exp/diag_test_fams.npz', qid=qid, PG=PG, PS=PS, PM=PM)
