"""E29 (review 2026-11-15): label-free transfer check of an identity network. Share of opponent sides whose largest player posterior exceeds a threshold,
TEST games (one network at a time: test_f) against TRAINING games (each scored by the network of its own fold), with the training games reweighted to the
test's handicap x colour mix. A larger / longer-trained network memorises more, so part of what it additionally identifies on training opponent sides does not
appear on the test: compare the ratios of two networks before trusting a harness difference between them.
  python transfer_ratio.py OIDFILE[:NAME] [OIDFILE[:NAME] ...]      (files with test_f; a per-fold file is restricted to its own fold's games)"""
import sys, os
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); g = np.load('data_proc/v11/games.npz'); r = np.random.default_rng(0)
for spec in sys.argv[1:]:
    f, name = (spec.split(':') + [os.path.basename(spec)])[:2]; o = np.load(f); idx = o['idx']; hd = g['hd'][idx].astype(int); col = g['color'][idx].astype(int); tr = o['train'][:, 10]; m = o['train'][:, :10].sum(1) > .5
    tk = pd.Series(o['test_key'].astype(str)); q = tk.str.split('#').str[0].values; tt = pd.read_pickle('data_proc/test_feats/test_table.pkl').set_index('key').loc[list(tk)]; th = tt['hd'].values.astype(int); tc = tt['color'].values.astype(int)
    tf = o['test_f'][:, :, 10] if 'test_f' in o.files else o['test'][None, :, 10]; cell_t = th * 2 + tc; cell = hd * 2 + col; w = np.bincount(cell_t, minlength=4) / len(cell_t); qs, qi = np.unique(q, return_inverse=True); out = []
    for thr in (.5, .9):
        a = np.array([np.mean(tr[m & (cell == c)] > thr) for c in range(4)]); st = (tf > thr).mean(0); b = np.array([st[cell_t == c].mean() for c in range(4)]); tr_w = float((a * w).sum()); te = float(st.mean())
        # bootstrap over test questions (the training share is treated as fixed: 190k+ games)
        sq = np.bincount(qi, weights=st, minlength=len(qs)); nq = np.bincount(qi, minlength=len(qs)); bs = [(lambda ii: sq[ii].sum() / nq[ii].sum())(r.integers(0, len(qs), len(qs))) / tr_w for _ in range(1000)]
        out.append(f'> {thr}: training {tr_w:.4f} (test mix) vs test {te:.4f}, ratio {te / tr_w:.3f} [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]; by cell HD0-B/HD0-W/HD1-B/HD1-W training ' + '/'.join(f'{v:.3f}' for v in a) + ' test ' + '/'.join(f'{v:.3f}' for v in b))
    print(f'{name} ({int(m.sum())} training games, {tf.shape[0]} network(s) on test):'); [print('   ' + l) for l in out]
