"""How many answers differ between two submission CSVs.  python experiments/diff_subs.py a.csv b.csv"""
import sys
import pandas as pd
a = pd.read_csv(sys.argv[1]); b = pd.read_csv(sys.argv[2]); m = a.merge(b, on='question_id', suffixes=('_a', '_b')); d = m[m.pred_rank_a != m.pred_rank_b]
print(f'{sys.argv[2]} vs {sys.argv[1]}: {len(d)} of {len(m)} answers differ' + (': ' + ', '.join(f'{q} {x}->{y}' for q, x, y in zip(d.question_id, d.pred_rank_a, d.pred_rank_b)) if len(d) else ''))
