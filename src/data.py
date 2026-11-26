"""Packed dataset access, MIL bag sampler, and query feature builder."""
import os, numpy as np, torch
from torch.utils.data import IterableDataset
from common import game_planes, game_planes_all, target_move_indices, setup_first, NUM_CLASSES, LEVELS
PROC = os.environ.get('AICUP_PROC', os.path.join(os.path.dirname(__file__), '..', 'data_proc'))  # AICUP_PROC=data_proc/v11 for the handicap-aware parse


class Packed:
    def __init__(self, root=PROC):
        g = np.load(os.path.join(root, 'games.npz'))
        self.label = g['label']; self.player = g['player']; self.color = g['color']; self.n_moves = g['n_moves']
        self.move_ptr = g['move_ptr']; self.cap_ptr = g['cap_ptr']
        self.hd = g['hd'] if 'hd' in g else np.zeros(len(self.label), np.int8)  # handicap (dataset v1.1); 0 for the v1.0 parse
        self.first = (self.hd >= 2).astype(np.int8)  # White moved first in handicap games
        self.moves = np.load(os.path.join(root, 'moves.npy'), mmap_mode='r')
        self.cap_move = np.load(os.path.join(root, 'cap_move.npy'), mmap_mode='r')
        self.cap_pt = np.load(os.path.join(root, 'cap_pt.npy'), mmap_mode='r')

    def game(self, i):
        a, b = self.move_ptr[i], self.move_ptr[i + 1]; c, d = self.cap_ptr[i], self.cap_ptr[i + 1]
        return np.asarray(self.moves[a:b]), np.asarray(self.cap_move[c:d]), np.asarray(self.cap_pt[c:d]), int(self.color[i])

    def game_ext(self, i):
        """moves, cap_move, cap_pt, color, setup stones, first (1 = White moved first)."""
        setup, first = setup_first(int(self.hd[i]))
        return (*self.game(i), setup, first)

    def planes(self, i, sel, use_opp=False, libs=False):
        mv, cm, cp, col, setup, first = self.game_ext(i)
        return game_planes_all(mv, cm, cp, col, sel, libs, setup, first) if (use_opp or libs) else game_planes(mv, cm, cp, col, sel, setup, first)

    def sample_moves_all(self, i, k, rng):
        """k target moves + k opponent moves of game i (sorted)."""
        n = int(self.n_moves[i]); col = int(self.color[i]); first = int(self.first[i])
        a = target_move_indices(n, col, first); b = target_move_indices(n, 1 - col, first)
        if k and len(a) > k: a = rng.choice(a, k, replace=False)
        if k and len(b) > k: b = rng.choice(b, k, replace=False)
        return np.sort(np.concatenate([a, b]))

    def sample_moves(self, i, k, rng, min_move=0):
        """k random target moves of game i (all if fewer)."""
        idx = target_move_indices(int(self.n_moves[i]), int(self.color[i]), int(self.first[i]))
        idx = idx[idx >= min_move]
        if len(idx) == 0:
            idx = target_move_indices(int(self.n_moves[i]), int(self.color[i]), int(self.first[i]))
        if k and len(idx) > k:
            idx = np.sort(rng.choice(idx, k, replace=False))
        return idx


def next_move_planes(moves, sel):
    """One-hot [len(sel),19,19] of the move following each selected move (all-zero if none): auxiliary policy target."""
    out = np.zeros((len(sel), 19, 19), np.uint8)
    nxt = np.asarray(sel) + 1; ok = nxt < len(moves)
    r, c = np.divmod(np.asarray(moves)[nxt[ok]].astype(int), 19); out[np.flatnonzero(ok), r, c] = 1
    return out


class BagDataset(IterableDataset):
    """Infinite stream of bags. Each bag = games of one player (level sampled uniformly),
    k target moves sampled per game. Yields (planes uint8 [P,C,19,19], label, next-move index int64 [P] (-1 if none))."""
    def __init__(self, packed, train_idx, games_range=(2, 8), moves_per_game=16, seed=0, augment=True, use_opp=False, libs=False):
        self.pk = packed; self.games_range = games_range; self.k = moves_per_game; self.seed = seed; self.augment = augment; self.use_opp = use_opp; self.libs = libs
        lab = packed.label[train_idx]; ply = packed.player[train_idx]
        self.by_level = []
        for li in range(NUM_CLASSES):
            sub = train_idx[lab == li]; p = ply[lab == li]
            order = np.argsort(p, kind='stable'); sub = sub[order]; p = p[order]
            uniq, start = np.unique(p, return_index=True)
            end = np.append(start[1:], len(p))
            self.by_level.append((sub, start, end))

    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        rng = np.random.default_rng(self.seed * 1000 + (wi.id if wi else 0) + int(torch.initial_seed()) % 100000)
        while True:
            li = int(rng.integers(NUM_CLASSES))
            sub, start, end = self.by_level[li]
            pi = int(rng.integers(len(start)))
            games = sub[start[pi]:end[pi]]
            n = int(rng.integers(self.games_range[0], self.games_range[1] + 1))
            chosen = rng.choice(games, min(n, len(games)), replace=False)
            parts, nxts = [], []
            for g in chosen:
                sel = self.pk.sample_moves_all(g, self.k, rng) if self.use_opp else self.pk.sample_moves(g, self.k, rng)
                p = self.pk.planes(g, sel, self.use_opp, self.libs); nm = next_move_planes(self.pk.game(g)[0], sel)
                if self.augment:  # random dihedral symmetry per game (same one for the policy target)
                    k = int(rng.integers(8)); p = symmetry(p, k); nm = symmetry(nm, k)
                parts.append(p); nxts.append(nm)
            x = np.ascontiguousarray(np.concatenate(parts)); nm = np.concatenate(nxts).reshape(len(x), -1)
            nxt = np.where(nm.any(1), nm.argmax(1), -1).astype(np.int64)
            yield torch.from_numpy(x), li, torch.from_numpy(nxt)


def symmetry(x, k):
    """Apply one of the 8 board symmetries to planes [..., 19, 19]. k in 0..7."""
    if k >= 4:
        x = np.flip(x, -1)
    return np.rot90(x, k % 4, axes=(-2, -1))


def collate_bags(batch):
    xs, ys, ptr, ns = [], [], [0], []
    for x, y, n in batch:
        xs.append(x); ys.append(y); ptr.append(ptr[-1] + len(x)); ns.append(n)
    return torch.cat(xs), torch.tensor(ys), torch.tensor(ptr), torch.cat(ns)


def query_planes(packed, game_ids, max_moves_per_game=0, rng=None, use_opp=False, libs=False, side='both'):
    """Planes for all (or up to max_moves_per_game evenly spaced) target moves of each game;
    with use_opp also the opponent's moves (same cap) in the 15-plane format."""
    parts, gptr = [], [0]
    for g in game_ids:
        n = int(packed.n_moves[g]); col = int(packed.color[g]); first = int(packed.first[g])
        idx = target_move_indices(n, col, first)
        if max_moves_per_game and len(idx) > max_moves_per_game:
            idx = idx[np.linspace(0, len(idx) - 1, max_moves_per_game).round().astype(int)]
        if use_opp:
            idx2 = target_move_indices(n, 1 - col, first)
            if max_moves_per_game and len(idx2) > max_moves_per_game:
                idx2 = idx2[np.linspace(0, len(idx2) - 1, max_moves_per_game).round().astype(int)]
            idx = idx2 if side == 'opp' else idx if side == 'target' else np.sort(np.concatenate([idx, idx2]))
        parts.append(packed.planes(g, idx, use_opp, libs)); gptr.append(gptr[-1] + len(idx))
    return np.concatenate(parts), np.asarray(gptr)
