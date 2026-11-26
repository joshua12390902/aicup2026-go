"""E29: label-free checks of a candidate built with the opponent-identity channel before it is handed over (lesson of 2026-11-12: a new family whose test
posteriors look different from the old ones is a bug until proven otherwise).
  python experiments/precheck_oid.py [OUT=submission_d1qy.csv] [GBM=agg_gbmY,agg_gbmYN] [SET=qsetY,qsetYN] [OIDFILE=data_proc/exp/idnet/oid_t0.npz] [TAGS=D1,D1b,C3,C3b,C1,F] [REF2=]
TAGS = the group files of the blend (review 2026-11-15 night: a blend with the D2 group must name D2,D2b here, otherwise its files are never looked at);
REF2 = another submission to compare OUT with (answers changed, direction, by size and colour, White-minus-Black) - e.g. the same build without the D2 group.
1. every family / group file: mean largest class probability and class marginals, next to the same file of the d1q families (agg_gbmO / ON, qset / qsetN)
2. candidate vs submission_d1q.csv: answers changed by size, by colour, by the number of confidently identified opponents of the question; answer histogram;
   White-minus-Black mean answer (the colour pattern of the test set must not move); size of the jumps
3. format: 800 rows, ids of submission_qs.csv, labels in LEVELS"""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from common import LEVELS
out = sys.argv[1] if len(sys.argv) > 1 else 'submission_d1qy.csv'; gpre = (sys.argv[2] if len(sys.argv) > 2 else 'agg_gbmY,agg_gbmYN').split(','); spre = (sys.argv[3] if len(sys.argv) > 3 else 'qsetY,qsetYN').split(','); oidf = sys.argv[4] if len(sys.argv) > 4 else 'data_proc/exp/idnet/oid_t0.npz'; TAGS = (sys.argv[5] if len(sys.argv) > 5 else 'D1,D1b,C3,C3b,C1,F').split(','); REF2 = sys.argv[6] if len(sys.argv) > 6 else ''
ref = {gpre[0]: 'agg_gbmO', gpre[1]: 'agg_gbmON', spre[0]: 'qset', spre[1]: 'qsetN'}; ix = {l: i for i, l in enumerate(LEVELS)}
print('1. families: mean largest class probability (new / d1q family) and the largest absolute difference of the class marginals')
for p in gpre + spre:
    for t in TAGS:
        a = np.load(f'submission_{p}{t}_probs.npz'); b = np.load(f'submission_{ref[p]}{t}_probs.npz'); assert (a['qid'] == b['qid']).all(); A, B = a['probs'], b['probs']
        print(f'   {p + t:14s} max-prob {A.max(1).mean():.3f} / {B.max(1).mean():.3f}; marginal difference {np.abs(A.mean(0) - B.mean(0)).max():.3f}; answers that differ {np.mean(A.argmax(1) != B.argmax(1)):.3f}; rows sum to 1: {np.allclose(A.sum(1), 1, atol=1e-4)}')
new = pd.read_csv(out); old = pd.read_csv('submission_d1q.csv'); qs = pd.read_csv('submission_qs.csv'); assert len(new) == 800 and list(new.columns) == ['question_id', 'pred_rank'] and set(new.question_id) == set(qs.question_id) and new.pred_rank.isin(LEVELS).all() and new.question_id.is_unique
print(f'3. format ok: {len(new)} rows, columns {list(new.columns)}, ids = submission_qs.csv, all labels in LEVELS')
T = pd.concat([pd.read_csv(f'tests/rank_prediction_test_{f}.csv', usecols=['question_id', 'num_games', 'color_1']) for f in ('public', 'private')]).set_index('question_id'); q = new.question_id.values
a = np.array([ix[x] for x in new.pred_rank]); b = np.array([ix[x] for x in old.set_index('question_id').pred_rank.loc[q]]); n = T.num_games.loc[q].values; c = np.array([0 if str(x).strip().upper().startswith('B') else 1 for x in T.color_1.loc[q]]); pub = np.array([str(x).startswith('pub') for x in q]); ch = a != b
o = np.load(oidf); k = pd.Series(o['test_key'].astype(str)).str.split('#').str[0].values; cf_ = (o['test_f'][:, :, 10] > .9).mean(0) if 'test_f' in o.files else (o['test'][:, 10] > .9).astype(float)   # per network, as in the harness (review 2026-11-15); files without test_f: the averaged summary (not comparable with the harness buckets)
conf = np.round(pd.Series(cf_).groupby(k).sum().loc[q].values); cm = pd.Series(o['test'][:, 10]).groupby(k).mean().loc[q].values
print(f'2. {out} vs submission_d1q.csv: answers changed {ch.sum()} of 800 ({ch.mean():.3f}); public {int((ch & pub).sum())}, private {int((ch & ~pub).sum())}; up {int((a > b).sum())}, down {int((a < b).sum())}; by two or more classes {int((np.abs(a - b) >= 2).sum())}')
print('   by size:', {int(s): f'{int(ch[n == s].sum())}/{int((n == s).sum())}' for s in (5, 10, 15, 20)}, '| by colour of the question player:', {('Black', 'White')[s]: f'{int(ch[c == s].sum())}/{int((c == s).sum())}' for s in (0, 1)})
print('   by the number of opponents identified with player posterior > 0.9 (per network, averaged over the networks and rounded):', {f'{lo}-{hi}': f'{int(ch[(conf >= lo) & (conf <= hi)].sum())}/{int(((conf >= lo) & (conf <= hi)).sum())} = {ch[(conf >= lo) & (conf <= hi)].mean():.2f}' for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 99))})
print(f'   White-minus-Black mean answer: new {a[c == 1].mean() - a[c == 0].mean():+.3f}, d1q {b[c == 1].mean() - b[c == 0].mean():+.3f}; mean answer new {a.mean():.3f} d1q {b.mean():.3f}; mean change Black {np.mean((a - b)[c == 0]):+.3f} White {np.mean((a - b)[c == 1]):+.3f}')
print('   answer histogram new:', {l: int((a == i).sum()) for i, l in enumerate(LEVELS)}); print('   answer histogram d1q:', {l: int((b == i).sum()) for i, l in enumerate(LEVELS)})
pz = os.path.splitext(out)[0] + '_probs.npz'
if os.path.exists(pz):
    A = np.load(pz)['probs']; rz = [f for f in ('submission_d1qz_probs.npz', 'submission_d1q_probs.npz') if os.path.exists(f) and os.path.abspath(f) != os.path.abspath(pz)]
    print(f'   blend posterior: mean largest class probability new {A.max(1).mean():.3f}' + ''.join(f', {f} {np.load(f)["probs"].max(1).mean():.3f}' for f in rz) + ' (a group whose files are flat or permuted shows here, not in the answer counts)')
if REF2:
    r2 = pd.read_csv(REF2).set_index('question_id').pred_rank.loc[q]; b2 = np.array([ix[x] for x in r2]); ch2 = a != b2
    print(f'4. {out} vs {REF2}: answers changed {ch2.sum()} of 800 (public {int((ch2 & pub).sum())}, private {int((ch2 & ~pub).sum())}); up {int((a > b2).sum())}, down {int((a < b2).sum())}; by two or more classes {int((np.abs(a - b2) >= 2).sum())}; by size', {int(s_): int(ch2[n == s_].sum()) for s_ in (5, 10, 15, 20)}, '; by colour', {('Black', 'White')[s_]: int(ch2[c == s_].sum()) for s_ in (0, 1)})
    print(f'   White-minus-Black mean answer: new {a[c == 1].mean() - a[c == 0].mean():+.3f}, {REF2} {b2[c == 1].mean() - b2[c == 0].mean():+.3f}; mean change Black {np.mean((a - b2)[c == 0]):+.3f} White {np.mean((a - b2)[c == 1]):+.3f}; by the number of identified opponents:', {f'{lo}-{hi}': f'{int(ch2[(conf >= lo) & (conf <= hi)].sum())}/{int(((conf >= lo) & (conf <= hi)).sum())}' for lo, hi in ((0, 0), (1, 1), (2, 2), (3, 99))})
