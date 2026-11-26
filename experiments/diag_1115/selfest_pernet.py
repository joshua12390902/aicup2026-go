"""Label-free: does averaging the question posteriors over the five identity networks (the test path of the E29 builds since 2026-11-15) deflate the self-estimated gain?
Input: single-pipeline (D1, k = 0) test predictions with the per-network question posteriors (a diagnostic copy of src/predict_stack.py that also writes *_pernet.npz;
see PLAN 2026-11-15 evening). The harness counterpart is the D1 seed-0 k-0 evaluation of experiments/diag_1115/selfest_gain.py (one network per game).
  python selfest_pernet.py DIR [PFX=Z]"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
D = sys.argv[1]; pfx = sys.argv[2] if len(sys.argv) > 2 else 'Z'; K = 10; Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.))
ld = lambda p: np.load(f'{D}/k0_{p}D1_pernet.npz'); z = ld(f'agg_gbm{pfx}'); qid = z['qid']
def get(p): y = ld(p); assert (y['qid'] == qid).all(); return y['pn'].astype(np.float64)
G = (get(f'agg_gbm{pfx}') + get(f'agg_gbm{pfx}N')) / 2; St = (get(f'qset{pfx}') + get(f'qset{pfx}N')) / 2; G0 = (get('agg_gbmO') + get('agg_gbmON'))[0] / 2; S0 = (get('qset') + get('qsetN'))[0] / 2
nrm = lambda Q: Q / Q.sum(-1, keepdims=True); n = np.arange(len(qid))
def rep(name, Q, Q0):
    a, b = decide(Q), decide(Q0); ES = Q @ S; mar = ES[n, a] - ES[n, b]; ch = a != b
    print(f'   {name:34s} self-estimated gain {mar.mean():+.4f} | changed {ch.mean():.3f}, per change {mar[ch].mean():+.3f} | largest class probability {Q.max(1).mean():.3f} / {Q0.max(1).mean():.3f} | self-estimated level {ES[n, a].mean():.4f}')
    return a
for fam, X, X0 in (('GBM + set (the d1q form)', nrm((G + St) / 2), nrm((G0 + S0) / 2)), ('GBM family', nrm(G), nrm(G0)), ('set family', nrm(St), nrm(S0))):
    print(f'{fam}: {X.shape[0]} identity networks, {X.shape[1]} test questions (one pipeline: D1 k = 0)'); A = [rep(f'network {k} alone', X[k], X0) for k in range(X.shape[0])]
    rep('mean over the single networks', X.mean(0), X0) if False else None
    g1 = np.mean([((X[k] @ S)[n, decide(X[k])] - (X[k] @ S)[n, decide(X0)]).mean() for k in range(X.shape[0])]); a = rep('average of the networks (the build)', X.mean(0), X0); A = np.array(A)
    agree = (A == A[0]).all(0); print(f'   single-network mean {g1:+.4f}; the five networks give the same answer in {agree.mean():.3f} of the questions; mean pairwise answer disagreement {np.mean([(A[i] != A[j]).mean() for i in range(len(A)) for j in range(i)]):.3f}; average-of-networks answer = majority answer in {np.mean([np.bincount(A[:, q], minlength=K).argmax() == a[q] for q in range(A.shape[1])]):.3f}')
