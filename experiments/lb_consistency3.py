"""Public-board consistency check for the E29 candidates (2026-11-15), in the spirit of lb_consistency2.py: AGGREGATE statistics only - no answer is changed or
chosen with them. How many public answers does a candidate change against submission_d1q.csv, how many of those lie in the "contested set" (public questions on
which any earlier uploaded variant differed from d1q - every one of those variants lost points there: either luck that favours d1q on that set (d1q was
re-chosen as the base on 2026-11-12 after those losses) or a systematic difference of the test; not decided), and what does the harness rate predict.
Review 2026-11-15: the per-change rate is the POOLED harness rate of the candidate's channel (t0: 0.137 = +0.0252 / 0.184; t2 + profiles: 0.183 = +0.0401 / 0.219;
until then 0.129, the lowest single evaluation) and the per-change sd is the measured one (harness 0.59-0.60, test posterior 0.58; until then 0.63).
  python experiments/lb_consistency3.py NAME=PUBLIC_SCORE [NAME=PUBLIC_SCORE ...]     NAME = variant name in submissions/ (e.g. d1qy=0.7529805)"""
import glob, sys
import numpy as np, pandas as pd
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src')); from common import LEVELS
ix = {l: i for i, l in enumerate(LEVELS)}; old = {'d1q': .7502214, 'qs': .7486, 'd1qm': .7423199, 'm75': .7330972, 'd1qi': .7432396, 'd2qi': .7429805, 'd2qis': .7404805}; new = dict((a.split('=')[0], float(a.split('=')[1])) for a in sys.argv[1:])
def load(nm):
    f = [x for x in glob.glob(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), f'submissions/*_{nm}_*.csv')) if 'DIAGNOSTIC' not in x]; assert len(f) == 1, (nm, f); return pd.read_csv(f[0]).set_index('question_id').pred_rank
S = {k: load(k) for k in list(old) + list(new)}; q = [x for x in S['d1q'].index if str(x).startswith('pub')]; A = {k: np.array([ix[v[x]] for x in q]) for k, v in S.items()}
cont = np.zeros(len(q), bool); lost = 0.
for k in old:
    if k != 'd1q': cont |= A[k] != A['d1q']
print(f'contested set: {cont.sum()} of {len(q)} public questions; the six earlier variants lost between {400 * min(old[k] - old["d1q"] for k in old if k != "d1q"):+.1f} and {400 * max(old[k] - old["d1q"] for k in old if k != "d1q"):+.1f} points against d1q on their changes there')
RATE = {'d1qy': 0.137, 'd1qz': 0.183, 'd1qzh': 0.183}; SDC = 0.59   # harness score gain per changed answer, pooled over the three single-colour evaluations; sd of the score difference per changed answer
for k, s in new.items():
    ch = A[k] != A['d1q']; nc, nn = int((ch & cont).sum()), int((ch & ~cont).sum()); tot = 400 * (s - old['d1q']); sd = SDC * np.sqrt(ch.sum()); HR = RATE.get(k, 0.137)
    al = {v: int((A[k][(A[v] != A['d1q']) & ch] == A[v][(A[v] != A['d1q']) & ch]).sum()) for v in ('d1qi', 'd1qm', 'm75')}
    print(f'{k}: public {s:.7f} = {tot:+.2f} points against d1q with {ch.sum()} changed answers (sampling sd about {sd:.1f} points = {sd / 400:.4f}); {nc} changes on the contested set ({nc / cont.sum():.0%} of it), {nn} elsewhere ({nn / (~cont).sum():.0%}); answers shared with earlier variants on common changes: {al}')
    print(f'   harness rate {HR} x transfer 0.9 on all changes: {0.9 * HR * ch.sum():+.1f} points (observed minus expected = {(tot - 0.9 * HR * ch.sum()) / sd:+.2f} sd); on the uncontested changes only: {0.9 * HR * nn:+.1f} points')
