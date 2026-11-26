"""Games for KataGo round D: every player brought to 30, then 40 analysed games (random symmetry), never re-analysing the A/B/C games.
Round C (20 per player) gave +0.009 / +0.010 for a pipeline on its own, log-loss -0.03; the curve was still rising.
  AICUP_PROC=data_proc/v11 python experiments/select_round_d.py"""
import os
import numpy as np, pandas as pd
g = np.load(os.path.join(os.environ.get('AICUP_PROC', 'data_proc/v11'), 'games.npz')); player = g['player']; n_moves = g['n_moves']
have = pd.concat([pd.read_pickle(f'data_proc/kata_games{t}.pkl')[['key', 'player']] for t in ('A', 'B_val', 'B_tr', 'C1', 'C2', 'C3')]).drop_duplicates('key')
done = set(have['key'].astype(int)); cnt = have.groupby('player').size().to_dict(); rng = np.random.default_rng(11); stages = {1: [], 2: []}; TARGET = {1: 30, 2: 40}
for p, ii in pd.Series(np.arange(len(player))).groupby(player):
    cand = [int(i) for i in ii.values if int(i) not in done and n_moves[i] >= 30]; rng.shuffle(cand); c = cnt.get(p, 0)
    for st in (1, 2):
        take = max(0, min(TARGET[st], c + len(cand)) - c); stages[st] += cand[:take]; cand = cand[take:]; c += take
for st in (1, 2):
    pd.DataFrame({'key': np.array(sorted(stages[st]), np.int64)}).to_pickle(f'data_proc/exp/keysD{st}.pkl')
    print(f'stage D{st} (to {TARGET[st]} games/player): {len(stages[st])} games, about {len(stages[st]) / 7000:.1f} GPU hours at 7,000 games/h', flush=True)
