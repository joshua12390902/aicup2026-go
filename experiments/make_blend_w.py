"""Final blend with explicit family / size-version weights (2026-11-17; the knob found by experiments/diag_1117/postproc_knobs.py).
  python -I experiments/make_blend_w.py OUT GROUPS GBM SET W_SET W_N [REF]
  e.g. python -I experiments/make_blend_w.py submission_d1qu3.csv D2:1,D1:2,C3:1,C1:1,F:1 agg_gbmU,agg_gbmUN qsetU,qsetUN 0.6 0.25 submission_d1qu2.csv
GBM / SET: the 1..n-size and the 5/10/15/20-size ('N') prefixes of the two families (in that order). Weights: family set W_SET, GBM 1 - W_SET; inside each
family the N version W_N, the other 1 - W_N; groups as make_blend_info.py (D2 / D1 / C3 average their two test extractions). With W_SET = W_N = 0.5 the
output must equal make_blend_info.py's (checked against REF when given: identical answers and probabilities)."""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import LEVELS, decide
out, gs, gp, sp, ws, wn = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4].split(','), float(sys.argv[5]), float(sys.argv[6]); REF = sys.argv[7] if len(sys.argv) > 7 else ''
TWO = ('D2', 'D1', 'C3'); groups = [([n, n + 'b'] if n in TWO else [n], float(w)) for n, w in (x.split(':') for x in gs.split(','))]
def blend(ws, wn):
    Q = 0; gt = sum(g for _, g in groups); qid = None
    for pres, wf in ((gp, 1 - ws), (sp, ws)):
        for tags, g in groups:
            for t in tags:
                for p, wv in zip(pres, (1 - wn, wn)):
                    z = np.load(f'submission_{p}{t}_probs.npz', allow_pickle=False); assert qid is None or (z['qid'] == qid).all(); Q = Q + z['probs'] * (wf * g / gt / len(tags) * wv); qid = z['qid']
    return qid, Q / Q.sum(1, keepdims=True)
qid, Q = blend(ws, wn); _, Qh = blend(.5, .5)
if REF:
    zr = np.load(os.path.splitext(REF)[0] + '_probs.npz'); assert (zr['qid'] == qid).all() and np.abs(zr['probs'] - Qh).max() < 1e-9, 'the (0.5, 0.5) blend does not reproduce REF'
    assert (pd.read_csv(REF).set_index('question_id').pred_rank.loc[qid].values == np.array([LEVELS[int(i)] for i in decide(Qh)])).all(); print(f'(0.5, 0.5) reproduces {REF}: probabilities and answers identical')
ref = pd.read_csv('submission_qs.csv'); pred = dict(zip(qid, decide(Q))); d = pd.DataFrame({'question_id': ref.question_id, 'pred_rank': [LEVELS[int(pred[q])] for q in ref.question_id]}); d.to_csv(out, index=False)
np.savez(os.path.splitext(out)[0] + '_probs.npz', qid=qid, probs=Q)
a = decide(Q); b = decide(Qh); pub = np.array([str(q).startswith('pub_') for q in qid]); K = 10; Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.))
ch = a != b; print(f'wrote {out}: w_set {ws} w_N {wn}; answers changed against the (0.5, 0.5) blend: {ch.sum()} of {len(a)} (public {(ch & pub).sum()}, private {(ch & ~pub).sum()}); by 2+ classes {(np.abs(a - b)[ch] >= 2).sum()}')
for P, nm in ((Q, 'new'), (Qh, 'old'), ((Q + Qh) / 2, 'mean')):
    g = (P * (S[:, a].T - S[:, b].T)).sum(1); print(f'   expected score difference under the {nm} posterior: public {g[pub].mean():+.4f} private {g[~pub].mean():+.4f}')
print(f'   mean KL(new || old) {(Q * np.log((Q + 1e-12) / (Qh + 1e-12))).sum(1).mean():.5f}')
