"""Opening-fingerprint tokens shared by the player-matching checks (see experiments/overlap_check.py)."""
import numpy as np, scipy.sparse as sp
K = 20; LENS = [4, 6, 8, 10, 12, 16, 20]; NB = 16777213
def canon(m, K_=None):
    K_ = m.shape[1] if K_ is None else K_; r, c = m // 19, m % 19; S = []
    for t in range(8):
        rr, cc = (18 - r if t & 1 else r), (18 - c if t & 2 else c)
        if t & 4: rr, cc = cc, rr
        v = rr * 19 + cc; v[m < 0] = 400; S.append(v)
    S = np.stack(S); G = m.shape[0]; alive = np.ones((8, G), bool)
    for t in range(K_):
        v = np.where(alive, S[:, :, t], 10 ** 6); alive &= S[:, :, t] == v.min(0)
    return S[alive.argmax(0), np.arange(G)]
def roll(A, lens, tag, col):
    h = np.full(len(A), np.uint64(tag * 7919 + 13)); out = []
    for t in range(A.shape[1]):
        h = h * np.uint64(1000003) + A[:, t].astype(np.uint64) + np.uint64(1)
        if t + 1 in lens: out.append(((h ^ (np.uint64(t + 1) << np.uint64(56)) ^ (col.astype(np.uint64) << np.uint64(62))) % np.uint64(NB)).astype(np.int64))
    return out
def tokens(M, col):
    """Opening fingerprints of each game: canonical prefixes (both players), absolute prefixes, the player's own first moves (absolute and
    canonical), and (opponent move, own reply) pairs of the first own moves."""
    R = np.where(M < 0, 400, M); G = len(M); idx = np.arange(6)[None] * 2 + col[:, None]; own = R[np.arange(G)[:, None], idx]; prev = np.where(idx - 1 >= 0, R[np.arange(G)[:, None], np.maximum(idx - 1, 0)], 401)
    out = roll(canon(M), LENS, 1, col) + roll(R, [2, 3, 4, 6, 8], 2, col) + roll(own, [1, 2, 3, 4, 5, 6], 3, col) + roll(canon(np.where(own == 400, -1, own)), [2, 3, 4, 5, 6], 4, col)
    for j in range(6): out.append((((prev[:, j].astype(np.uint64) * np.uint64(977) + own[:, j].astype(np.uint64)) * np.uint64(31) + np.uint64(j) + np.uint64(5 << 20)) ^ (col.astype(np.uint64) << np.uint64(62))) % np.uint64(NB))
    return np.stack([o.astype(np.int64) for o in out], 1)
def bag(rows, toks, nrows):
    A = sp.csr_matrix((np.ones(toks.size), (np.repeat(rows, toks.shape[1]), toks.ravel())), shape=(nrows, NB)); A.sum_duplicates(); A.data = 1 + np.log(A.data); return A
def norm(A, idf):
    A = A.multiply(idf).tocsr(); n = np.sqrt(A.multiply(A).sum(1)).A1; n[n == 0] = 1; return sp.diags(1 / n) @ A
