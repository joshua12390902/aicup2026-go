"""Raw move sequences as tokens for the game-sequence Transformer (src/mseq_train.py): no engine, every move of all 1M training games.
One token per move with board-replay features that do not depend on the board orientation: side, captures, liberties and size of the new
group, neighbouring stones, local density, edge line, distance to the previous moves, atari given / escaped, ko, and the canonical 3x3
pattern around the point (colours relative to the mover). The point itself is kept for a learned embedding (random symmetry at training).
  AICUP_PROC=data_proc/v11 NUMBA_NUM_THREADS=12 python src/mseq_data.py --out data_proc/mseq     # F.npy [T, NF] uint8, pt.npy int16, pat.npy uint16
Test games go through tokens_of(moves, hd, color) with the same replay."""
import argparse, os, sys, time
import numpy as np, numba as nb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HANDICAP_POINTS
NF = 20; CARD = [2, 16, 16, 32, 5, 5, 5, 5, 5, 16, 16, 64, 11, 20, 20, 5, 9, 2, 9, 2]
DR = np.array([-1, -1, 0, 1, 1, 1, 0, -1]); DC = np.array([0, 1, 1, 1, 0, -1, -1, -1])  # N NE E SE S SW W NW
HP = np.zeros((10, 9), np.int32); HPN = np.zeros(10, np.int32)
for k, v in HANDICAP_POINTS.items(): HP[k, :len(v)] = v; HPN[k] = len(v)


def _canon_table():
    T = np.zeros(65536, np.uint16)
    for code in range(65536):
        v = [(code >> (2 * i)) & 3 for i in range(8)]; best = code
        for refl in (0, 1):
            w = v if not refl else [v[(8 - i) % 8] for i in range(8)]
            for rot in range(4):
                u = [w[(i + 2 * rot) % 8] for i in range(8)]; c = sum(x << (2 * i) for i, x in enumerate(u)); best = min(best, c)
        T[code] = best
    return T


@nb.njit(cache=True)
def _group(board, p, mark, lmark, stamp, stack):
    colr = board[p]; size = 0; libs = 0; stack[0] = p; sp = 1; mark[p] = stamp
    while sp > 0:
        sp -= 1; q = stack[sp]; size += 1; r = q // 19; c = q % 19
        for k in range(4):
            rr = r + (-1 if k == 0 else (1 if k == 1 else 0)); cc = c + (-1 if k == 2 else (1 if k == 3 else 0))
            if rr < 0 or rr > 18 or cc < 0 or cc > 18: continue
            u = rr * 19 + cc
            if board[u] == 0:
                if lmark[u] != stamp: lmark[u] = stamp; libs += 1
            elif board[u] == colr and mark[u] != stamp:
                mark[u] = stamp; stack[sp] = u; sp += 1
    return size, libs


@nb.njit(cache=True)
def _remove(board, p, stack):
    colr = board[p]; stack[0] = p; sp = 1; board[p] = 0; n = 1
    while sp > 0:
        sp -= 1; q = stack[sp]; r = q // 19; c = q % 19
        for k in range(4):
            rr = r + (-1 if k == 0 else (1 if k == 1 else 0)); cc = c + (-1 if k == 2 else (1 if k == 3 else 0))
            if rr < 0 or rr > 18 or cc < 0 or cc > 18: continue
            u = rr * 19 + cc
            if board[u] == colr: board[u] = 0; stack[sp] = u; sp += 1; n += 1
    return n


@nb.njit(cache=True)
def replay(moves, first, setup, tcol, F, pat, canon, DR_, DC_):
    n = len(moves); board = np.zeros(361, np.int8); mark = np.zeros(361, np.int32); lmark = np.zeros(361, np.int32); stack = np.empty(400, np.int32); stamp = 0
    for s in setup: board[s] = 1
    prev = -1; prevb = -1; prevw = -1
    for t in range(n):
        p = int(moves[t]); colr = 1 if (t + first) % 2 == 0 else 2; opp = 3 - colr; r = p // 19; c = p % 19
        code = 0; ao = 0; ap = 0; ae = 0; do = 0; dp = 0
        for k in range(8):
            rr = r + DR_[k]; cc = c + DC_[k]
            if rr < 0 or rr > 18 or cc < 0 or cc > 18: v = 3
            else:
                b = board[rr * 19 + cc]; v = 0 if b == 0 else (1 if b == colr else 2)
            code |= v << (2 * k)
            if k % 2 == 0:
                if v == 1: ao += 1
                elif v == 2: ap += 1
                elif v == 0: ae += 1
            else:
                if v == 1: do += 1
                elif v == 2: dp += 1
        pat[t] = canon[code]; o2 = 0; p2 = 0; s4 = 0
        for rr in range(max(0, r - 4), min(18, r + 4) + 1):
            for cc in range(max(0, c - 4), min(18, c + 4) + 1):
                b = board[rr * 19 + cc]
                if b != 0:
                    s4 += 1
                    if abs(rr - r) <= 2 and abs(cc - c) <= 2:
                        if b == colr: o2 += 1
                        else: p2 += 1
        mo = 0; mp = 0
        for k in range(4):
            rr = r + (-1 if k == 0 else (1 if k == 1 else 0)); cc = c + (-1 if k == 2 else (1 if k == 3 else 0))
            if rr < 0 or rr > 18 or cc < 0 or cc > 18: continue
            u = rr * 19 + cc
            if board[u] != 0:
                stamp += 1; sz, lb = _group(board, u, mark, lmark, stamp, stack)
                if board[u] == colr: mo = lb if mo == 0 else min(mo, lb)
                else: mp = lb if mp == 0 else min(mp, lb)
        cap = 0; atari = 0; size = 0; libs = 0; occ = 1 if board[p] != 0 else 0
        if occ == 0:
            board[p] = colr; s0 = stamp + 1
            for k in range(4):
                rr = r + (-1 if k == 0 else (1 if k == 1 else 0)); cc = c + (-1 if k == 2 else (1 if k == 3 else 0))
                if rr < 0 or rr > 18 or cc < 0 or cc > 18: continue
                u = rr * 19 + cc
                if board[u] == opp and mark[u] < s0:
                    stamp += 1; sz, lb = _group(board, u, mark, lmark, stamp, stack)
                    if lb == 0: cap += _remove(board, u, stack)
                    elif lb == 1: atari += 1
            stamp += 1; size, libs = _group(board, p, mark, lmark, stamp, stack)
        own_prev = prevb if colr == 1 else prevw
        d1 = 19 if prev < 0 else max(abs(prev // 19 - r), abs(prev % 19 - c)); d2 = 19 if own_prev < 0 else max(abs(own_prev // 19 - r), abs(own_prev % 19 - c))
        F[t, 0] = 1 if (colr - 1) == tcol else 0; F[t, 1] = min(cap, 15); F[t, 2] = min(libs, 15); F[t, 3] = min(size, 31); F[t, 4] = ao; F[t, 5] = ap; F[t, 6] = ae; F[t, 7] = do; F[t, 8] = dp
        F[t, 9] = min(o2, 15); F[t, 10] = min(p2, 15); F[t, 11] = min(s4, 63); F[t, 12] = min(min(r, 18 - r), min(c, 18 - c)) + 1; F[t, 13] = d1; F[t, 14] = d2; F[t, 15] = atari; F[t, 16] = min(mo, 8)
        F[t, 17] = 1 if (cap == 1 and size == 1 and libs == 1) else 0; F[t, 18] = min(mp, 8); F[t, 19] = occ
        prev = p
        if colr == 1: prevb = p
        else: prevw = p
    return 0


@nb.njit(parallel=True, cache=True)
def replay_all(moves, ptr, first, hd, tcol, HP_, HPN_, F, pat, canon, DR_, DC_):
    for g in nb.prange(len(ptr) - 1):
        a = ptr[g]; b = ptr[g + 1]; h = min(int(hd[g]), 9); setup = HP_[h, :HPN_[h]] if h >= 2 else HP_[0, :0]
        replay(moves[a:b], int(first[g]), setup, int(tcol[g]), F[a:b], pat[a:b], canon, DR_, DC_)


_CANON = None
def tokens_of(moves, hd, color):
    """One game (test side): moves uint16 point ids, hd, color 0 black / 1 white -> (pt int16 [n], pat uint16 [n], F uint8 [n, NF])."""
    global _CANON
    if _CANON is None: _CANON = _canon_table()
    n = len(moves); F = np.zeros((n, NF), np.uint8); pat = np.zeros(n, np.uint16); h = min(int(hd), 9)
    replay(np.asarray(moves, np.uint16), 1 if hd >= 2 else 0, HP[h, :HPN[h]] if h >= 2 else HP[0, :0], int(color), F, pat, _CANON, DR, DC); return np.asarray(moves, np.int16), pat, F


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); a = ap.parse_args(); root = os.environ.get('AICUP_PROC', 'data_proc/v11'); os.makedirs(a.out, exist_ok=True)
    g = np.load(os.path.join(root, 'games.npz')); ptr = g['move_ptr'].astype(np.int64); hd = g['hd'].astype(np.int32) if 'hd' in g else np.zeros(len(ptr) - 1, np.int32); first = (hd >= 2).astype(np.int32); tcol = g['color'].astype(np.int32)
    moves = np.load(os.path.join(root, 'moves.npy')); T = int(ptr[-1]); print(len(ptr) - 1, 'games,', T, 'moves', flush=True); t0 = time.time(); canon = _canon_table(); print(f'pattern table: {len(np.unique(canon))} canonical 3x3 patterns ({time.time() - t0:.0f}s)', flush=True)
    F = np.zeros((T, NF), np.uint8); pat = np.zeros(T, np.uint16); t0 = time.time(); replay_all(moves[:T], ptr, first, hd, tcol, HP, HPN, F, pat, canon, DR, DC); print(f'replay {time.time() - t0:.0f}s', flush=True)
    # check against the captures recorded by parse_sgf.py
    cp = g['cap_ptr']; rec = np.diff(cp)[:20000]; mine = np.add.reduceat(F[:ptr[20000], 1].astype(np.int64), ptr[:20000]); big = F[:ptr[20000], 1] == 15
    print(f'captured stones per game, first 20000 games: recorded {rec.sum()}, replay {mine.sum()} (capped at 15 per move, {int(big.sum())} capped moves); games that differ {(rec != mine).sum()}; occupied-point moves {int(F[:, 19].sum())}', flush=True)
    np.save(os.path.join(a.out, 'F.npy'), F); np.save(os.path.join(a.out, 'pt.npy'), moves[:T].astype(np.int16)); np.save(os.path.join(a.out, 'pat.npy'), pat); print('feature maxima', F.max(0).tolist(), 'against cardinalities', CARD, flush=True)


if __name__ == '__main__':
    main()
