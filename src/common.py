"""Shared constants, SGF parsing, Go board replay, and feature planes."""
import os, re
import numpy as np

LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
RANK_TO_ID = {lv: i for i, lv in enumerate(LEVELS)}
NUM_CLASSES = len(LEVELS)
BOARD = 19
NPTS = BOARD * BOARD
MAX_MOVES = 512  # games longer than this are truncated

_MOVE_RE = re.compile(r';([BW])\[([a-s][a-s])\]')
_HD_RE = re.compile(r'HD\[(\d+)\]')

# Handicap games in this dataset (v1.1 tag HD[n]): the handicap stones are NOT in the SGF and the move
# colours are recorded flipped (the first ';B[..]' is really White's move). Verified by replay 2026-11-01:
# only "stones on these points + colours flipped" replays every HD2..9 game without an illegal move.
HANDICAP_SGF = {2: 'pd dp', 3: 'dd pd dp', 4: 'dd pd dp pp', 5: 'dd pd dp pp jj', 6: 'dd pd dp pp dj pj',
                7: 'dd pd dp pp dj pj jj', 8: 'dd pd dp pp dj pj jd jp', 9: 'dd pd dp pp dj pj jd jp jj'}


def sgf_pt(s):
    return (ord(s[1]) - 97) * 19 + (ord(s[0]) - 97)


HANDICAP_POINTS = {k: np.array([sgf_pt(x) for x in v.split()], np.uint16) for k, v in HANDICAP_SGF.items()}
_NO_SETUP = np.zeros(0, np.uint16)


_DETECT_HD = os.environ.get('AICUP_DETECT_HD', '') not in ('', '0')  # test-day fallback when the SGFs carry no HD[n] tag


def parse_handicap(sgf: str) -> int:
    m = _HD_RE.search(sgf[:300])
    if m: return int(m.group(1))
    if _DETECT_HD:
        from hd_detect import detect_handicap  # lazy: LightGBM model data_proc/hd_detect.txt (src/hd_detect.py --train)
        return detect_handicap(parse_moves(sgf))
    return 0


def setup_first(hd):
    """(initial black stones, first): first=1 means move index 0 was played by White."""
    return (HANDICAP_POINTS[min(int(hd), 9)], 1) if hd >= 2 else (_NO_SETUP, 0)


def mover_of(i, first=0):
    """0 black / 1 white for move index i."""
    return (i + first) & 1


def parse_moves(sgf: str) -> np.ndarray:
    """Return uint16 point indices (row*19+col) of the move sequence.
    Assumes strict B/W alternation starting with B (verified on the dataset).
    Passes (B[] / B[tt]) are not matched and simply skipped."""
    ms = _MOVE_RE.findall(sgf)
    if os.environ.get('AICUP_STRICT_SGF', '1') == '1':   # review 2026-11-07: a pass (B[] / B[tt]) or a colour out of turn would silently shift the move parity
        assert ';B[]' not in sgf and ';W[]' not in sgf and ';B[tt]' not in sgf and ';W[tt]' not in sgf, 'pass move in SGF'
        assert all(m[0] == 'BW'[i & 1] for i, m in enumerate(ms)), 'moves do not alternate B/W starting with B'
    pts = [(ord(r) - 97) * BOARD + (ord(c) - 97) for _, (c, r) in ((m[0], m[1]) for m in ms)]
    return np.asarray(pts[:MAX_MOVES], dtype=np.uint16)


# ---- neighbor table ----
_NEIGH = []
for p in range(NPTS):
    r, c = divmod(p, BOARD)
    n = []
    if r > 0: n.append(p - BOARD)
    if r < BOARD - 1: n.append(p + BOARD)
    if c > 0: n.append(p - 1)
    if c < BOARD - 1: n.append(p + 1)
    _NEIGH.append(tuple(n))
NEIGH = tuple(_NEIGH)


def replay_captures(moves, setup=(), first=0):
    """Replay a game (colors alternate from index 0; move 0 is Black unless first=1) and return the list of
    (move_index, captured_point) pairs. setup = initial black stones (handicap). Suicide is treated as
    removing own group (never happens on server games). Ko is not checked (not needed for replay)."""
    board = [0] * NPTS  # 0 empty, 1 black, 2 white
    for p in setup: board[int(p)] = 1
    caps = []
    for i, p in enumerate(moves):
        p = int(p)
        me = 1 + ((i + first) & 1)
        opp = 3 - me
        board[p] = me
        for q in NEIGH[p]:
            if board[q] == opp:
                # flood fill group of q, check liberties
                stack = [q]; seen = {q}; lib = False
                while stack:
                    x = stack.pop()
                    for y in NEIGH[x]:
                        b = board[y]
                        if b == 0:
                            lib = True; break
                        if b == opp and y not in seen:
                            seen.add(y); stack.append(y)
                    if lib: break
                if not lib:
                    for x in seen:
                        board[x] = 0
                        caps.append((i, x))
        # suicide check for own group (rare)
        stack = [p]; seen = {p}; lib = False
        while stack:
            x = stack.pop()
            for y in NEIGH[x]:
                b = board[y]
                if b == 0:
                    lib = True; break
                if b == me and y not in seen:
                    seen.add(y); stack.append(y)
            if lib: break
        if not lib:
            for x in seen:
                board[x] = 0
                caps.append((i, x))
    return caps


# ---- feature planes ----
NUM_PLANES = 14
NUM_PLANES_ALL = 15  # + plane 14: mover is the target player
NUM_LIB_PLANES = 6   # own libs 1/2/3+, opp libs 1/2/3+
HIST = 8


def game_planes(moves, cap_move, cap_pt, target_color, sel, setup=(), first=0):
    """Build planes for selected move indices of one game.
    moves: uint16 [T]; cap_move/cap_pt: captures of this game (sorted by move);
    target_color: 0 black / 1 white; sel: sorted array of move indices (all must be
    moves played by the target, i.e. sel % 2 == target_color).
    Returns uint8 array [len(sel), NUM_PLANES, 19, 19], state AFTER the selected move,
    from the target's perspective:
      0 own stones, 1 opp stones, 2 empty, 3..10 last 8 moves (3 = the selected move itself),
      11 target is black, 12 ones, 13 progress (move_index*255//400).
    setup / first: handicap stones and whether White moved first (see setup_first)."""
    T = len(moves)
    out = np.zeros((len(sel), NUM_PLANES, NPTS), dtype=np.uint8)
    board = np.zeros(NPTS, dtype=np.int8)  # 1 black, 2 white
    for p in setup: board[int(p)] = 1
    ci = 0; ncap = len(cap_move)
    si = 0
    sel = np.asarray(sel)
    for i in range(T):
        if si >= len(sel):
            break
        board[moves[i]] = 1 + ((i + first) & 1)
        while ci < ncap and cap_move[ci] == i:
            board[cap_pt[ci]] = 0
            ci += 1
        if i == sel[si]:
            me = 1 + target_color
            o = out[si]
            o[0] = board == me
            o[1] = board == (3 - me)
            o[2] = board == 0
            for h in range(HIST):
                j = i - h
                if j < 0:
                    break
                o[3 + h, moves[j]] = 1
            if target_color == 0:
                o[11] = 1
            o[12] = 1
            o[13] = min(255, i * 255 // 400)
            si += 1
    return out.reshape(len(sel), NUM_PLANES, BOARD, BOARD)


def target_move_indices(n_moves, target_color, first=0):
    """Indices of moves played by target_color (0 black / 1 white); first=1 if move 0 was White's."""
    return np.arange((target_color + first) & 1, n_moves, 2)


def score_metric(pred, true):
    """Official metric: 1 exact, e^-1 for +-1, else 0. Arrays of class ids."""
    pred = np.asarray(pred); true = np.asarray(true)
    d = np.abs(pred - true)
    return float(np.mean(np.where(d == 0, 1.0, np.where(d == 1, np.exp(-1), 0.0))))


def decide(probs):
    """Metric-aware decision: argmax_k P(k) + e^-1 (P(k-1)+P(k+1)). probs [..., 10]."""
    p = np.asarray(probs, dtype=np.float64)
    pad = np.zeros(p.shape[:-1] + (NUM_CLASSES + 2,))
    pad[..., 1:-1] = p
    exp = p + np.exp(-1) * (pad[..., :-2] + pad[..., 2:])
    return exp.argmax(-1)


_LIB_STRUCT = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]])


def liberty_planes(board2d, me):
    """board2d int8 [19,19] with 1 black / 2 white. Returns uint8 [6,19,19]:
    own groups with 1,2,3+ liberties, then opp groups with 1,2,3+ liberties."""
    from scipy import ndimage
    empty = board2d == 0
    out = np.zeros((6, BOARD, BOARD), dtype=np.uint8)
    for side, col in ((0, me), (1, 3 - me)):
        stones = board2d == col
        lab, n = ndimage.label(stones, structure=_LIB_STRUCT)
        if n == 0:
            continue
        pairs = []
        # for each direction: empty point p adjacent to group g -> pair (g, p)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            L = np.zeros_like(lab); E = np.zeros_like(empty)
            if dr == 1:   L[1:, :] = lab[:-1, :]; E[1:, :] = empty[1:, :]
            if dr == -1:  L[:-1, :] = lab[1:, :]; E[:-1, :] = empty[:-1, :]
            if dc == 1:   L[:, 1:] = lab[:, :-1]; E[:, 1:] = empty[:, 1:]
            if dc == -1:  L[:, :-1] = lab[:, 1:]; E[:, :-1] = empty[:, :-1]
            m = (L > 0) & E
            if m.any():
                pairs.append(L[m].astype(np.int32) * NPTS + np.flatnonzero(m.ravel()).astype(np.int32))
        libs = np.zeros(n + 1, np.int32)
        if pairs:
            u = np.unique(np.concatenate(pairs)) // NPTS
            libs += np.bincount(u, minlength=n + 1)
        lib_map = libs[lab]  # per stone, liberties of its group
        out[side * 3 + 0] = stones & (lib_map == 1)
        out[side * 3 + 1] = stones & (lib_map == 2)
        out[side * 3 + 2] = stones & (lib_map >= 3)
    return out


def game_planes_all(moves, cap_move, cap_pt, target_color, sel, libs=False, setup=(), first=0):
    """Like game_planes but sel may contain moves of either side. Planes are from the MOVER's
    perspective (0 own stones, 1 opp stones, 11 mover is black) and plane 14 = mover is the target.
    Returns uint8 [len(sel), 15, 19, 19]."""
    T = len(moves)
    NP = NUM_PLANES_ALL + (NUM_LIB_PLANES if libs else 0)
    out = np.zeros((len(sel), NP, NPTS), dtype=np.uint8)
    board = np.zeros(NPTS, dtype=np.int8)
    for p in setup: board[int(p)] = 1
    ci = 0; ncap = len(cap_move); si = 0
    sel = np.asarray(sel)
    for i in range(T):
        if si >= len(sel):
            break
        board[moves[i]] = 1 + ((i + first) & 1)
        while ci < ncap and cap_move[ci] == i:
            board[cap_pt[ci]] = 0
            ci += 1
        if i == sel[si]:
            mover = (i + first) & 1; me = 1 + mover
            o = out[si]
            if libs:
                o[NUM_PLANES_ALL:] = liberty_planes(board.reshape(BOARD, BOARD), me).reshape(NUM_LIB_PLANES, NPTS)
            o[0] = board == me
            o[1] = board == (3 - me)
            o[2] = board == 0
            for h in range(HIST):
                j = i - h
                if j < 0:
                    break
                o[3 + h, moves[j]] = 1
            if mover == 0:
                o[11] = 1
            o[12] = 1
            o[13] = min(255, i * 255 // 400)
            if mover == target_color:
                o[14] = 1
            si += 1
    return out.reshape(len(sel), NP, BOARD, BOARD)


def plane_count(use_opp, libs):
    return (NUM_PLANES_ALL if (use_opp or libs) else NUM_PLANES) + (NUM_LIB_PLANES if libs else 0)
