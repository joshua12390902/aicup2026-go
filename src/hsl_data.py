"""KataGo input features (22 binary planes + 19 global, model version 15) for positions of our packed games, built with KataGo's python code.
Position = state BEFORE the selected move (the side to move is the player who plays it), action = the move's board position; this is the
(s, a) pair the human-SL policy scores. Handicap stones are placed as setup, White moves first (common.setup_first).
Binary planes are bit-packed ([22, 46] uint8 per position, np.packbits over the 361 points)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hsl import RULES
from common import setup_first, mover_of, target_move_indices
from katago.game.board import Board
from katago.game.gamestate import GameState
from katago.game.features import Features
from katago.train import modelconfigs
_feat = None


def features():
    global _feat
    if _feat is None: _feat = Features(modelconfigs.b18c384nbt, 19)
    return _feat


def game_inputs(moves, hd, sel):
    """moves: point indices (row*19+col) in play order; sel: sorted move indices to encode.
    Returns bin [n,22,46] uint8 (packed), glob [n,19] float32, act [n] int16 (tensor position 0..360 of the played move), n <= len(sel) (stops at an illegal move)."""
    feat = features(); setup, first = setup_first(int(hd)); gs = GameState(19, RULES)
    for p in setup: gs.board.set_stone(Board.BLACK, gs.board.loc(int(p) % 19, int(p) // 19))
    if first: gs.board.pla = Board.WHITE
    gs.boards[0] = gs.board.copy()
    want = set(int(i) for i in sel); B, G, A = [], [], []
    for i, p in enumerate(moves):
        pla = Board.WHITE if mover_of(i, first) else Board.BLACK; loc = gs.board.loc(int(p) % 19, int(p) // 19)
        if gs.board.pla != pla: gs.board.pla = pla  # defensive: our data has strict alternation, but keep the side to move right
        if i in want:
            b, g = gs.get_input_features(feat); B.append(np.packbits(b[0].reshape(22, 361) > 0.5, axis=1)); G.append(g[0]); A.append(feat.loc_to_tensor_pos(loc, gs.board))
        if not gs.board.would_be_legal(pla, loc): break
        gs.play(pla, loc)
    if not B: return np.zeros((0, 22, 46), np.uint8), np.zeros((0, 19), np.float32), np.zeros(0, np.int16)
    return np.stack(B), np.stack(G).astype(np.float32), np.asarray(A, np.int16)


def unpack(bin_packed):
    """[n,22,46] uint8 -> [n,22,19,19] float32"""
    return np.unpackbits(bin_packed, axis=2)[:, :, :361].reshape(len(bin_packed), 22, 19, 19).astype(np.float32)


def target_positions(n_moves, color, first, cap):
    """Indices of the target player's moves, at most cap evenly spaced."""
    idx = target_move_indices(int(n_moves), int(color), int(first))
    if cap and len(idx) > cap: idx = idx[np.linspace(0, len(idx) - 1, cap).round().astype(int)]
    return idx


_pk = None


def _worker(args):
    global _pk
    from data import Packed
    if _pk is None: _pk = Packed()
    g, cap, side = args; moves, _, _, col = _pk.game(g); hd = int(_pk.hd[g]); first = int(_pk.first[g])
    if side == 'target': sel = target_positions(len(moves), col, first, cap)
    elif side == 'opp': sel = target_positions(len(moves), 1 - col, first, cap)
    else: sel = np.sort(np.concatenate([target_positions(len(moves), col, first, cap), target_positions(len(moves), 1 - col, first, cap)]))
    b, gl, a = game_inputs(moves, hd, sel); mover = np.asarray([mover_of(i, first) for i in sel[:len(a)]], np.int8)
    return g, b, gl, a, mover


def build_many(games, cap, side='target', nproc=12, chunksize=4):
    """Generator over (game id, bin, glob, act, mover) in input order, bounded memory (imap)."""
    from multiprocessing import Pool
    with Pool(nproc) as pool:
        for r in pool.imap(_worker, [(int(g), cap, side) for g in games], chunksize=chunksize): yield r
