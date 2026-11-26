"""Do the test-path features equal the training table on the same games? Uses the fake test (its games are training games, data_proc/fake_test/dups.csv maps them).
  python experiments/check_table.py data_proc/fake_test/workF/test_table.pkl data_proc/kata_gamesF.pkl
Prints, per feature group, the difference in units of the training standard deviation. With fixed symmetry the two paths should agree up to rounding."""
import sys
import numpy as np, pandas as pd
te = pd.read_pickle(sys.argv[1]); tr = pd.read_pickle(sys.argv[2]).drop_duplicates('key').set_index('key'); d = pd.read_csv('data_proc/fake_test/dups.csv')
m = {f'{q}#{k}': int(g) for q, k, g in zip(d.question_id, d.k, d.train_game)}; te = te[te['key'].isin(m) & te['key'].map(m).isin(tr.index)]; a = te.set_index('key'); b = tr.loc[[m[k] for k in a.index]]
cols = [c for c in a.columns if c in b.columns and c not in ('key', 'label', 'player', 'qid') and pd.api.types.is_numeric_dtype(a[c]) and not c.startswith('cnn_')]; print(len(a), 'games matched,', len(cols), 'features')
sd = tr[cols].std().replace(0, 1).values; x = np.abs(a[cols].values.astype(float) - b[cols].values.astype(float)) / sd; med = np.nanmedian(x, 0); mx = np.nanmax(x, 0)
print(f'|diff| / sd: median over features of the median {np.median(med):.5f}, of the max {np.median(mx):.5f}; features with max > 0.01: {(mx > .01).sum()}; NaN pattern differs in {int((a[cols].isna().values != b[cols].isna().values).sum())} cells')
for i in np.argsort(-mx)[:12]: print(f'  {cols[i]:28s} median {med[i]:.5f} max {mx[i]:.4f}')
