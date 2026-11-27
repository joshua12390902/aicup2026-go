"""Rebuild the answers of the final submission (submission_d1qr5.csv, private leaderboard 0.8238) from the 48 saved per-model test probability files and
compare them with the uploaded file. Reads only saved outputs; trains and predicts nothing.
  python -I scripts/verify_final_submission.py [PRED_DIR=outputs/predictions] [UPLOADED=submissions/2026-11-21_pub0.8427_d1qr5_...csv]
    downloaded from the private Hugging Face repo (docs/REPRODUCE.md section 4): the defaults;
    after a rebuild from scratch (docs/REPRODUCE.md section 6): python -I scripts/verify_final_submission.py . submission_d1qr5.csv
    (checks that the blend reproduces the file the build wrote; a rebuild is not guaranteed to match the uploaded file answer for answer).
The 48 files: PRED_DIR/submission_<P><G>_probs.npz with P in agg_gbmR, agg_gbmRN, qsetR, qsetRN, qsetRM, qsetRMN and G in D2, D2b, D1, D1b, C3, C3b, C1, F
  (6 x 8). Written by experiments/chain_oid_sub.sh (the first four P for D1, D1b, C3, C3b, C1, F), experiments/chain_oid_sub_d2.sh (the first four P for
  D2, D2b) and experiments/chain_mt_build.sh (qsetRM, qsetRMN for all eight G), all called from experiments/chain_r9.sh.
Blend (experiments/make_blend_w3.py, the last step of experiments/chain_mt_build.sh):
  families: question GBM .4 (agg_gbmR, agg_gbmRN), set Transformer .3 (qsetR, qsetRN), multi-task set Transformer .3 (qsetRM, qsetRMN); the two members of a family
  (questions of 1..20 games / of 5, 10, 15, 20 games) weigh the same;
  groups of training data D2 : D1 : C3 : C1 : F = 1 : 2 : 1 : 1 : 1; D2, D1 and C3 average two test-time KataGo extractions (suffix b = the second one);
  rows renormalised; decision: the rank k with the largest expected score P(k) + e^-1 (P(k-1) + P(k+1)).
Exit code 0 only if every answer agrees with the uploaded file."""
import csv, glob, hashlib, os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRED = sys.argv[1] if len(sys.argv) > 1 else 'outputs/predictions'
HOW = 'download them as in docs/REPRODUCE.md, section 4'
ups = sys.argv[2:3] or glob.glob('submissions/2026-11-21_pub0.8427_d1qr5_*.csv')
if not ups or not os.path.exists(ups[0]): sys.exit(f'uploaded file not found (submissions/2026-11-21_pub0.8427_d1qr5_*.csv); {HOW}')
UP = ups[0]
LEV = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
FAMILIES = [(.4, ['agg_gbmR', 'agg_gbmRN']), (.3, ['qsetR', 'qsetRN']), (.3, ['qsetRM', 'qsetRMN'])]
GROUPS = [(1., ['D2', 'D2b']), (2., ['D1', 'D1b']), (1., ['C3', 'C3b']), (1., ['C1']), (1., ['F'])]
need = [f'{PRED}/submission_{m}{t}_probs.npz' for _, ms in FAMILIES for m in ms for _, ts in GROUPS for t in ts]
miss = [f for f in need if not os.path.exists(f)]
if miss: sys.exit(f'{len(miss)} of {len(need)} probability files missing in {PRED}: ' + ', '.join(os.path.basename(f) for f in miss) + f'; {HOW}')
S = np.array([[1. if i == j else (np.exp(-1) if abs(i - j) == 1 else 0.) for j in range(10)] for i in range(10)])
Q = np.zeros((800, 10)); qid = None; n = 0; gsum = sum(g for g, _ in GROUPS)
for wf, members in FAMILIES:
    for m in members:
        for g, tags in GROUPS:
            for t in tags:
                z = np.load(f'{PRED}/submission_{m}{t}_probs.npz', allow_pickle=False); P = z['probs'].astype(np.float64); n += 1
                assert P.shape == (800, 10) and np.isfinite(P).all() and np.abs(P.sum(1) - 1).max() < 1e-5, f'{m}{t}: bad probabilities'
                if qid is None: qid = z['qid']
                assert (z['qid'] == qid).all(), f'{m}{t}: question order differs'
                Q += wf / len(members) * g / gsum / len(tags) * P
Q /= Q.sum(1, keepdims=True); mine = dict(zip([str(q) for q in qid], (LEV[k] for k in (Q @ S).argmax(1))))
with open(UP, newline='') as f: rows = list(csv.reader(f))[1:]
same = sum(mine[q] == a for q, a in rows)
print(f'{n} probability files from {PRED}; uploaded file {UP} (md5 {hashlib.md5(open(UP, "rb").read()).hexdigest()}, {len(rows)} rows)')
print(f'answers recomputed from the saved probabilities: {same}/{len(rows)} identical to the uploaded file')
sys.exit(0 if same == len(rows) == 800 else 1)
