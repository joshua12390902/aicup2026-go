"""Group split by player: hold out a fraction of players per level as validation,
and build fixed pseudo-queries (5-20 games of one player) from the validation players.
Writes data_proc/split.npz"""
import argparse, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import LEVELS
OUT = os.path.join(os.path.dirname(__file__), '..', 'data_proc')


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--val-frac', type=float, default=0.15); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-queries-per-player', type=int, default=4)
    a = ap.parse_args()
    g = np.load(os.path.join(OUT, 'games.npz'))
    label, player = g['label'], g['player']
    rng = np.random.default_rng(a.seed)
    val_players = []
    for li in range(len(LEVELS)):
        ps = np.unique(player[label == li])
        rng.shuffle(ps)
        k = max(1, int(round(len(ps) * a.val_frac)))
        val_players.append(ps[:k])
    val_players = np.concatenate(val_players)
    is_val = np.isin(player, val_players)
    train_idx = np.flatnonzero(~is_val); val_idx = np.flatnonzero(is_val)
    # pseudo queries: for each val player, shuffle games, chunk with sizes U{5..20}
    q_games, q_ptr, q_label = [], [0], []
    for p in val_players:
        gi = np.flatnonzero(player == p); rng.shuffle(gi)
        pos = 0; made = 0
        while pos < len(gi) and made < a.max_queries_per_player:
            n = int(rng.integers(5, 21))
            chunk = gi[pos:pos + n]
            if len(chunk) < 5:
                break
            q_games.append(chunk); q_ptr.append(q_ptr[-1] + len(chunk)); q_label.append(label[chunk[0]]); pos += n; made += 1
    q_games = np.concatenate(q_games); q_ptr = np.asarray(q_ptr, np.int64); q_label = np.asarray(q_label, np.int8)
    np.savez(os.path.join(OUT, 'split.npz'), train_idx=train_idx, val_idx=val_idx, val_players=val_players,
             q_games=q_games, q_ptr=q_ptr, q_label=q_label)
    print(f'train games {len(train_idx)}, val games {len(val_idx)}, val players {len(val_players)}, pseudo-queries {len(q_label)} '
          f'(avg {np.diff(q_ptr).mean():.1f} games), per-level queries {np.bincount(q_label, minlength=10).tolist()}')


if __name__ == '__main__':
    main()
