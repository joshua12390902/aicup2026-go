"""Free-form but regularised estimate of the test class prior (MAP-EM: Saerens et al. EM with a Dirichlet prior of kappa pseudo-questions
per class centred on the balanced mix) against the one-parameter estimate of experiments/prior_adapt.py, on simulated 800-question tests
with known class mixes: balanced, natural^0.3, natural, and random mixes (Dirichlet around balanced, concentration 30 per class).
Then both estimates on the real test probabilities (no labels).   python experiments/prior_adapt2.py"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd
from common import decide, LEVELS
from agg_compare import scores
O = 'data_proc/exp/qbig/'; g = (np.load(O + 'gbm_k0_q0.npy') + np.load(O + 'gbmN_k0_q0.npy')) / 2; s = (np.load(O + 'set_k0_q0.npy') + np.load(O + 'setN_k0_q0.npy')) / 2; p = .4 * g + .6 * s
z = np.load('runs/cv_ABC3d0_v5/oof.npz'); y = z['label'].astype(int); player = z['player']
by = {int(q): gg.values for q, gg in pd.Series(np.arange(len(y))).groupby(player)}; pls = np.array(sorted(by)); rq = np.random.default_rng(0)
Q = [(q, rq.choice(by[q], min(int(rq.choice([5, 10, 15, 20])), len(by[q])), replace=False)) for q in pls for _ in range(2)]; qy = np.array([y[by[q][0]] for q, _ in Q])
nat = np.asarray(json.load(open('runs/cv_ABC3d0_v5/meta.json'))['prior_natural_players']); LAM = np.linspace(-1, 2, 61); W = np.stack([(nat ** l / (nat ** l).sum()) / nat for l in LAM])
def lam_hat(P): return LAM[int(np.argmax(np.log(P @ W.T).sum(0)))]
def map_em(P, kappa, it=200):
    pi = np.full(10, .1)
    for _ in range(it):
        r_ = P * (pi / nat); r_ /= r_.sum(1, keepdims=True); pi = (r_.sum(0) + kappa) / (len(P) + 10 * kappa)
    return pi
def dec_pi(P, pi): u = P * (pi / nat); return decide(u / u.sum(1, keepdims=True))
def one(P): l = float(np.clip(lam_hat(P), 0, 1)); v = nat ** l; return v / v.sum()
if __name__ == '__main__':
    r = np.random.default_rng(0); KS = (25, 50, 100, 200); print('truth          | natural | balanced | oracle | one-parameter | MAP-EM kappa ' + ' / '.join(map(str, KS)) + ' || differences to natural: one-parameter, MAP-EM ...')
    def run(name, truths):
        R = []
        for t in truths:
            w = t[qy] / nat[qy]; w /= w.sum(); ii = r.choice(len(p), 800, p=w); P = p[ii]; yy = qy[ii]; sc = lambda pi: scores(dec_pi(P, pi), yy).mean()
            R.append([sc(nat), sc(np.full(10, .1)), sc(t), sc(one(P))] + [sc(map_em(P, k)) for k in KS])
        R = np.array(R); m = R.mean(0); print(f'{name:14s} | {m[0]:.4f} | {m[1]:.4f} | {m[2]:.4f} | {m[3]:.4f} | ' + ' / '.join(f'{v:.4f}' for v in m[4:]) + ' || ' + ', '.join(f'{v:+.4f}' for v in (m[3:] - m[0])), flush=True)
    N = 300; bal = np.full(10, .1); run('balanced', [bal] * N); l3 = nat ** .3 / (nat ** .3).sum(); run('natural^0.3', [l3] * N); run('natural', [nat] * N); run('random (c=30)', [r.dirichlet(np.full(10, 30.)) for _ in range(N)]); run('random (c=10)', [r.dirichlet(np.full(10, 10.)) for _ in range(N)])
    files = ['submission_agg_gbmOC3_probs.npz', 'submission_agg_gbmONC3_probs.npz', 'submission_agg_gbmOC3b_probs.npz', 'submission_agg_gbmONC3b_probs.npz', 'submission_agg_gbmOC1_probs.npz', 'submission_agg_gbmONC1_probs.npz', 'submission_agg_gbmOF_probs.npz', 'submission_agg_gbmONF_probs.npz']
    T = np.mean([np.load(f)['probs'] for f in files], 0); print('real test (GBM blend of submission_c3x.csv), estimated class mix in %  [' + ' '.join(LEVELS) + ']')
    print('  one-parameter :', np.round(100 * one(T), 1).tolist(), ' lambda', lam_hat(T))
    for k in KS: print(f'  MAP-EM k={k:3d} :', np.round(100 * map_em(T, k), 1).tolist())
    print('  answers under natural / one-parameter / MAP-EM 50:', np.bincount(dec_pi(T, nat), minlength=10).tolist(), np.bincount(dec_pi(T, one(T)), minlength=10).tolist(), np.bincount(dec_pi(T, map_em(T, 50)), minlength=10).tolist())
