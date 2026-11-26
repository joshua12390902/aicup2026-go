"""Hysteresis version of a candidate (2026-11-15): the answer of the reference file (the same models without the channel: submission_d1q.csv) is kept unless
the candidate's own posterior prefers its answer by an expected-score margin >= DELTA.  Harness (experiments/hyst_cmp.py): DELTA 0.03-0.05 costs 0.0002-0.0009
(not significant) against the plain decision and drops the low-margin changes (11-19% of the changed answers), the kind of change that lost on the public
board six times. Fully programmatic; DELTA is fixed from the harness, not tuned on any public score.
  python experiments/make_hyst.py CAND_probs.npz OUT.csv [DELTA=0.05] [REF=submission_d1q.csv]
Scale of DELTA (2026-11-15 evening): the harness margin belongs to ONE pipeline with ONE identity network per game; a production posterior is an average over five
identity networks, five pipelines and four groups, so its margins are smaller (submission_d1qz: quantiles 20 / 30 / 50% of the changed answers 0.041 / 0.064 / 0.118
against 0.053 / 0.083 / 0.153 in the harness, ratio 0.77). The harness operating point delta = 0.05 (drops 19% of the changes, costs 0.0009) is therefore
DELTA = 0.05 * 0.77 = 0.0385 for that file (drops 27 of 138 = 20%; the same file for any DELTA in [0.037, 0.040]); DELTA = 0.05 would drop 26% (harness delta 0.07, cost 0.0020)."""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import LEVELS, decide
pf, out = sys.argv[1], sys.argv[2]; dl = float(sys.argv[3]) if len(sys.argv) > 3 else .05; reff = sys.argv[4] if len(sys.argv) > 4 else 'submission_d1q.csv'
z = np.load(pf, allow_pickle=False); qid = z['qid'].astype(str); Q = z['probs']; ix = {l: i for i, l in enumerate(LEVELS)}; ref = pd.read_csv(reff).set_index('question_id').pred_rank; b = np.array([ix[ref[q]] for q in qid]); a = decide(Q)
K = len(LEVELS); Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.)); ES = Q @ S; mar = ES[np.arange(len(a)), a] - ES[np.arange(len(a)), b]; fin = np.where((a != b) & (mar >= dl), a, b)
order = pd.read_csv('submission_qs.csv').question_id; pos = {q: i for i, q in enumerate(qid)}; assert set(order) == set(qid); d = pd.DataFrame({'question_id': order, 'pred_rank': [LEVELS[int(fin[pos[q]])] for q in order]}); d.to_csv(out, index=False)
pub = np.array([q.startswith('pub') for q in qid]); ch0 = a != b; ch = fin != b
print(f'wrote {out}: reference {reff}, delta {dl}; plain decision changes {ch0.sum()} answers of the reference (public {int((ch0 & pub).sum())}), with hysteresis {ch.sum()} (public {int((ch & pub).sum())}); dropped changes {int((ch0 & ~ch).sum())} (public {int((ch0 & ~ch & pub).sum())}); margins of the changes: 10/50/90% {np.round(np.quantile(mar[ch0], [.1, .5, .9]), 3)}')
print(f'   self-estimated score under the candidate posterior: plain {ES[np.arange(len(a)), a].mean():.4f}, hysteresis {ES[np.arange(len(a)), fin].mean():.4f}, reference answers {ES[np.arange(len(a)), b].mean():.4f}; answer histogram {dict(zip(LEVELS, np.bincount(fin, minlength=K).tolist()))}')
