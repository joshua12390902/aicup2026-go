"""Games for KataGo round C: bring every player up to 10, then 15, then 20 analysed games (random symmetry), never re-analysing the A/B games.
One pickle per stage (data_proc/exp/keysC1.pkl .. keysC3.pkl, column key) so a stopped extraction still gives complete stages.
Why: the test questions have 5/10/15/20 games (100 each per file) while the analysed training players have 6 games (median), so the second
level never sees a 15- or 20-game question and the first level trains on 5.6% of the 1M games.
  AICUP_PROC=data_proc/v11 python experiments/select_round_c.py"""
import os
import numpy as np, pandas as pd
g = np.load(os.path.join(os.environ.get('AICUP_PROC', 'data_proc/v11'), 'games.npz')); player = g['player']; n_moves = g['n_moves']
have = pd.concat([pd.read_pickle(t)[['key', 'player']] for t in ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']]).drop_duplicates('key')
done = set(have['key'].astype(int)); cnt = have.groupby('player').size().to_dict(); rng = np.random.default_rng(7); stages = {1: [], 2: [], 3: []}; TARGET = {1: 10, 2: 15, 3: 20}
for p, ii in pd.Series(np.arange(len(player))).groupby(player):
    cand = [int(i) for i in ii.values if int(i) not in done and n_moves[i] >= 30]; rng.shuffle(cand); c = cnt.get(p, 0)
    for st in (1, 2, 3):
        take = max(0, min(TARGET[st], c + len(cand)) - c); stages[st] += cand[:take]; cand = cand[take:]; c += take
for st in (1, 2, 3):
    pd.DataFrame({'key': np.array(sorted(stages[st]), np.int64)}).to_pickle(f'data_proc/exp/keysC{st}.pkl')
    print(f'stage {st} (to {TARGET[st]} games/player): {len(stages[st])} games, about {len(stages[st]) / 7000:.1f} GPU hours at 7,000 games/h', flush=True)
