"""Who made the last recorded move: storing player (training) vs test player (test), per handicap x colour cell and per question length. Label-free."""
import sys, numpy as np, pandas as pd
import os
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, f'{R}/src'); from common import parse_moves, parse_handicap
g = np.load(f'{R}/data_proc/v11/games.npz'); m = (g['hd'] <= 1) & (g['n_moves'] >= 40); n = g['n_moves'][m].astype(int); c = g['color'][m].astype(int); hd = g['hd'][m].astype(int); last = ((n - 1) % 2) == c
T = []
for f in ('public', 'private'):
    df = pd.read_csv(f'{R}/tests/rank_prediction_test_{f}.csv')
    for _, q in df.iterrows():
        cc = 0 if str(q['color_1']).strip().upper().startswith('B') else 1
        for k in range(1, int(q['num_games']) + 1): s = q[f'sgf_{k}']; T.append((len(parse_moves(s)), parse_handicap(s), cc, int(q['num_games']), q['question_id']))
T = pd.DataFrame(T, columns=['n', 'hd', 'c', 'ng', 'q']); T['last'] = ((T['n'] - 1) % 2) == T['c']
for h in (0, 1):
    for cc in (0, 1):
        mm = (hd == h) & (c == cc); tt = T[(T.hd == h) & (T.c == cc)]; p = tt['last'].mean(); print(f'hd {h} colour {"BW"[cc]}: training {last[mm].mean():.4f} (n={mm.sum()}) | test {p:.4f} +- {np.sqrt(p * (1 - p) / len(tt)):.4f} (n={len(tt)})')
qm = T.groupby('q')['last'].mean(); print(f'test, question-level: mean {qm.mean():.4f}, sd over questions {qm.std():.3f}; by question length: ' + ', '.join(f'{k}: {T[T.ng == k]["last"].mean():.4f}' for k in (5, 10, 15, 20)))
