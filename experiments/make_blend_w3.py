"""Final blend with three families (2026-11-17, R5): GBM, set, multi-task set; inside each family the 1..n and the 5/10/15/20 version are averaged.
  python -I experiments/make_blend_w3.py OUT GROUPS GBM SET MT W_GBM W_SET W_MT
  e.g. python -I experiments/make_blend_w3.py submission_d1qu5.csv D2:1,D1:2,C3:1,C1:1,F:1 agg_gbmU,agg_gbmUN qsetU,qsetUN qsetUM,qsetUMN 0.4 0.3 0.3
Checks: with W_MT = 0 the code reproduces submission_d1qu2.csv (.5 / .5) and submission_d1qu4.csv (.4 / .6) exactly (probabilities and answers).
Env (2026-11-18, review of the R6 chain): W3_REFS=FILE:W_GBM:W_SET[,...] two-family blends of the same families that must be reproduced (default: the two
R3 / R4 files above - valid for the U prefix only); W3_CMP=FILE[,...] other submissions to compare with (their stored probabilities; no assertion).
Prints the answers changed against R3 and R4 and the expected score differences under the posteriors."""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import LEVELS, decide
out, gs = sys.argv[1], sys.argv[2]; FAM = [sys.argv[3].split(','), sys.argv[4].split(','), sys.argv[5].split(',')]; W = [float(x) for x in sys.argv[6:9]]; assert abs(sum(W) - 1) < 1e-9
TWO = ('D2', 'D1', 'C3'); groups = [([n, n + 'b'] if n in TWO else [n], float(w)) for n, w in (x.split(':') for x in gs.split(','))]
def blend(ws):
    Q = 0; gt = sum(g for _, g in groups); qid = None
    for pres, wf in zip(FAM, ws):
        if wf == 0: continue
        for tags, g in groups:
            for t in tags:
                for p in pres:
                    z = np.load(f'submission_{p}{t}_probs.npz', allow_pickle=False); assert qid is None or (z['qid'] == qid).all(); Q = Q + z['probs'] * (wf * g / gt / len(tags) / len(pres)); qid = z['qid']
    return qid, Q / Q.sum(1, keepdims=True)
def lab(Q): return np.array([LEVELS[int(i)] for i in decide(Q)])
REFS = {}
for ref, ws in [(r.split(':')[0], (float(r.split(':')[1]), float(r.split(':')[2]), 0.)) for r in os.environ.get('W3_REFS', 'submission_d1qu2.csv:.5:.5,submission_d1qu4.csv:.4:.6').split(',') if r]:   # two-family blends of the SAME families that must be reproduced
    qid, Qr = blend(ws); zr = np.load(os.path.splitext(ref)[0] + '_probs.npz'); assert (zr['qid'] == qid).all() and np.abs(zr['probs'] - Qr).max() < 1e-9, f'{ref} not reproduced'
    assert (pd.read_csv(ref).set_index('question_id').pred_rank.loc[qid].values == lab(Qr)).all(); REFS[ref] = Qr; print(f'{ws}: reproduces {ref} (probabilities and answers)')
qid, Q = blend(W)
for c in [c for c in os.environ.get('W3_CMP', '').split(',') if c]:   # other submissions, compared through their own stored probabilities (no assertion)
    if not os.path.exists(os.path.splitext(c)[0] + '_probs.npz'): print(f'  (comparison {c} skipped: its _probs.npz is not here)'); continue   # e.g. a rebuild from scratch
    zc = np.load(os.path.splitext(c)[0] + '_probs.npz'); assert (zc['qid'] == qid).all(); REFS[c] = zc['probs']
ref = pd.read_csv('submission_qs.csv'); pred = dict(zip(qid, decide(Q)))
pd.DataFrame({'question_id': ref.question_id, 'pred_rank': [LEVELS[int(pred[q])] for q in ref.question_id]}).to_csv(out, index=False); np.savez(os.path.splitext(out)[0] + '_probs.npz', qid=qid, probs=Q)
a = decide(Q); pub = np.array([str(q).startswith('pub_') for q in qid]); Dm = np.abs(np.arange(10)[:, None] - np.arange(10)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.))
print(f'wrote {out}: weights GBM {W[0]} set {W[1]} multi-task {W[2]}')
for name, Qr in REFS.items():
    b = decide(Qr); ch = a != b; print(f'  vs {name}: answers changed {ch.sum()} (public {(ch & pub).sum()}, private {(ch & ~pub).sum()}); by 2+ classes {(np.abs(a - b)[ch] >= 2).sum()}; KL {(Q * np.log((Q + 1e-12) / (Qr + 1e-12))).sum(1).mean():.5f}')
    for P, nm in ((Q, 'new'), (Qr, 'old'), ((Q + Qr) / 2, 'mean')):
        g = (P * (S[:, a].T - S[:, b].T)).sum(1); print(f'     expected score difference under the {nm} posterior: public {g[pub].mean():+.4f} private {g[~pub].mean():+.4f}')
print(f'  self-estimated score (own posterior): public {(Q * S[:, a].T).sum(1)[pub].mean():.4f} private {(Q * S[:, a].T).sum(1)[~pub].mean():.4f}')
