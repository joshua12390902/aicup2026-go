"""Label-free: training activity (games in the scoring model's training folds) of the player an identity file names as the opponent, among confident
identifications, training opponent sides (fold 0, reweighted to the test's handicap x colour mix) vs test opponent sides (fold-0 model). A test opponent
population of less active players would make test identification harder for reasons other than memory.
  python -I ident_activity.py OIDFILE_f0 [OIDFILE_f0 ...]"""
import sys, numpy as np, pandas as pd
import os
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, f'{R}/src'); from common import parse_handicap
g = np.load(f'{R}/data_proc/v11/games.npz'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= 40)); pl = g['player'][idx].astype(np.int64); fold = (idx.astype(np.int64) * 2654435761 % 1000003) % 5
ntr = np.bincount(pl[fold != 0], minlength=pl.max() + 1); hd = g['hd'][idx].astype(int); col = g['color'][idx].astype(int); cell = hd * 2 + col
rows = {}
for f in ('public', 'private'):
    df = pd.read_csv(f'{R}/tests/rank_prediction_test_{f}.csv')
    for _, q in df.iterrows():
        c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1
        for k in range(1, int(q['num_games']) + 1): rows[f'{q["question_id"]}#{k}'] = parse_handicap(q[f'sgf_{k}']) * 2 + c
for f in sys.argv[1:]:
    o = np.load(f); m = (o['train'][:, :10].sum(1) > .5); tk = o['test_key'].astype(str); tcell = np.array([rows[k] for k in tk]); wt = np.bincount(tcell, minlength=4) / len(tcell); wc = np.bincount(cell[m], minlength=4) / m.sum(); W = (wt / wc)[cell]
    pm = o['topp'][:, 0]; ti = o['topi'][:, 0]; tpm = o['test_topp_f'][0, :, 0]; tti = o['test_topi_f'][0, :, 0]; print(f'{f.split("/")[-1]}:')
    for thr in (.5, .9):
        a = m & (pm > thr); b = tpm > thr; la = np.log1p(ntr[ti[a]]); lb_ = np.log1p(ntr[tti[b]]); qa = np.bincount(np.searchsorted([50, 150, 400], ntr[ti[a]], side='right'), weights=W[a], minlength=4); qb = np.bincount(np.searchsorted([50, 150, 400], ntr[tti[b]], side='right'), minlength=4)
        print(f'   > {thr}: identified opponent\'s training games: mean log1p training {np.average(la, weights=W[a]):.3f} test {lb_.mean():.3f} (sd {lb_.std():.2f}, n {b.sum()}); share <50/50-150/150-400/>=400 training ' + '/'.join(f'{v:.3f}' for v in qa / qa.sum()) + ' test ' + '/'.join(f'{v:.3f}' for v in qb / qb.sum()))
