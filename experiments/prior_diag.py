import sys, os, json, glob
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
from common import LEVELS, decide
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
fams = ['agg_gbmO', 'agg_gbmON', 'qset', 'qsetN']; grp = ['C3', 'C3b', 'C1', 'F']
files = [f'submission_{f}{g}_probs.npz' for f in fams for g in grp]
Z = [np.load(p, allow_pickle=False) for p in files]; qid = Z[0]['qid']
assert all((z['qid'] == qid).all() for z in Z)
Q = sum(z['probs'] for z in Z) / len(Z)
sub = pd.read_csv('submission_qs.csv').set_index('question_id').pred_rank; subu = pd.read_csv('submission_qs_uniform.csv').set_index('question_id').pred_rank
pn = decide(Q); print('natural file reproduced:', (np.array([LEVELS[int(i)] for i in pn]) == sub.loc[qid].values).mean())
ok = None
for st in sorted(glob.glob('runs/cv_AB*_v5/meta.json')):
    m = json.load(open(st))
    if 'prior_natural_players' not in m: continue
    prior = np.asarray(m['prior_natural_players']); U = Q / prior; U /= U.sum(1, keepdims=True); pu = decide(U)
    r = (np.array([LEVELS[int(i)] for i in pu]) == subu.loc[qid].values).mean()
    if r == 1.0: ok = (st, prior, U, pu); break
print('uniform file reproduced with', ok[0]); prior, U, pu = ok[1], ok[2], ok[3]
print('natural prior:', dict(zip(LEVELS, np.round(prior, 4))))
pub = np.array([str(q).startswith('pub_') for q in qid]); d = pub & (pn != pu); print('public questions that differ:', d.sum())
K = len(LEVELS); S = np.exp(-np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]).astype(float)); S[np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]) > 1] = 0  # S[truth, answer]
gain = S[:, pu[d]].T - S[:, pn[d]].T          # (n_diff, K): score change per true class
obs = (0.7309987 - 0.7486411) * 400
rng = np.random.default_rng(0); N = 400000
def sim(P):
    P = P[d] / P[d].sum(1, keepdims=True); c = P.cumsum(1); u = rng.random((N, d.sum())); t = (u[:, :, None] > c[None]).sum(2).clip(0, K - 1)
    return gain[np.arange(d.sum())[None, :], t].sum(1)
res = {}
for name, lam in [('natural', 0.0), ('0.25', 0.25), ('0.5', 0.5), ('0.75', 0.75), ('uniform', 1.0), ('-0.5 (sharper than natural)', -0.5)]:
    P = Q / prior ** lam; P /= P.sum(1, keepdims=True); g = sim(P)
    res[name] = g
    dens = (np.abs(g - obs) < 0.75).mean()
    print(f'test distribution = natural/prior^{lam:+.2f} [{name}]: expected {g.mean()/400:+.4f} +- {g.std()/400:.4f}; z of observed {(obs - g.mean())/g.std():+.2f}; P(diff <= observed) {(g <= obs + 1e-6).mean():.4f}; P(|diff - observed| < 0.75 pt) {dens:.4f}')
print('observed', obs / 400, 'points', obs)
a = (np.abs(res['natural'] - obs) < 0.75).mean(); b = (np.abs(res['uniform'] - obs) < 0.75).mean(); c = (np.abs(res['0.5'] - obs) < 0.75).mean()
print(f'likelihood ratio natural : uniform = {a / max(b, 1e-9):.1f}; natural : halfway = {a / max(c, 1e-9):.1f}')
# what the model itself expects for the two files on the public questions
for nm, P in [('natural', Q), ('uniform', U)]:
    P = P / P.sum(1, keepdims=True)
    print(f'if test = {nm}: expected public score natural-decoded {(P[pub] * S[:, pn[pub]].T).sum(1).mean():.4f}, uniform-decoded {(P[pub] * S[:, pu[pub]].T).sum(1).mean():.4f}')
# changes by type
from collections import Counter
print(Counter((LEVELS[int(a)], LEVELS[int(b)]) for a, b in zip(pn[d], pu[d])))
