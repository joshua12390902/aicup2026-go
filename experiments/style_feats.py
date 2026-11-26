"""Hand-crafted style features per game, for both sides (t_sty_* = the target player, o_sty_* = the opponent), replayed from the packed
move store (data_proc/v11: moves.npy, games.npz, cap_move.npy, cap_pt.npy). No engine. PLAN 2026-11-07: are there rank signals in the
raw move habits (tenuki, local answers, line heights, contact play, captures, ko, endgame lines, first-move type, who was to move at the end)
that the KataGo features and the CNN logits miss?
  python experiments/style_feats.py --tables data_proc/kata_gamesA.pkl ... --out data_proc/exp/sty
writes <out>/<table file name>: the table plus the new columns (same rows, same order) -> give those files to stack_cv.py --table.
  python experiments/style_feats.py --check 3000     # replay sanity checks on the first games of table A
"""
import sys, os, argparse, time
import numpy as np, pandas as pd, numba
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import setup_first

NAMES = ['tenuki5', 'local2', 'dist_prev', 'dist_own', 'line1', 'line2', 'line3', 'line4', 'line5p', 'open_line3', 'open_line4', 'contact',
         'attach', 'solid', 'lonely', 'cap_rate', 'cap_stones', 'cap_big', 'lost_stones', 'ko', 'end_line12', 'first_star', 'first_komoku',
         'first_sansan', 'first_other', 'dist_center', 'to_move_end']
NF = len(NAMES)


@numba.njit(cache=True)
def _game(moves, cmv, cpt, first, setup, out, err):
    """out: (2, NF) float32, side 0 = black, 1 = white. err[0] += stones placed on occupied points (replay sanity)."""
    board = np.zeros(361, np.int8)
    for s in setup: board[s] = 1
    n = len(moves); nside = np.zeros(2); j = 0
    tenuki = np.zeros(2); local = np.zeros(2); dprev = np.zeros(2); down = np.zeros(2); nprev = np.zeros(2); nown = np.zeros(2)
    line = np.zeros((2, 5)); oline = np.zeros((2, 2)); nopen = np.zeros(2); contact = np.zeros(2); attach = np.zeros(2); solid = np.zeros(2); lonely = np.zeros(2)
    caprate = np.zeros(2); capst = np.zeros(2); capbig = np.zeros(2); lost = np.zeros(2); ko = np.zeros(2); endl = np.zeros(2); nend = np.zeros(2)
    ftype = np.zeros((2, 4)); dcen = np.zeros(2); ncen = np.zeros(2); lastown = np.full(2, -1); prevcap = 0; prevp = -1
    for i in range(n):
        p = int(moves[i]); me = ((i + first) & 1); r = p // 19; c = p % 19
        if board[p] != 0: err[0] += 1
        ao = 0; am = 0
        for q in (p - 19, p + 19, p - 1, p + 1):
            if q < 0 or q >= 361: continue
            if (q == p - 1 and c == 0) or (q == p + 1 and c == 18): continue
            if board[q] == me + 1: am += 1
            elif board[q] != 0: ao += 1
        nside[me] += 1
        if prevp >= 0:
            d = max(abs(r - prevp // 19), abs(c - prevp % 19)); dprev[me] += d; nprev[me] += 1
            if d >= 5: tenuki[me] += 1
            if d <= 2: local[me] += 1
        if lastown[me] >= 0:
            down[me] += max(abs(r - lastown[me] // 19), abs(c - lastown[me] % 19)); nown[me] += 1
        li = min(min(r, 18 - r), min(c, 18 - c)) + 1; line[me, min(li, 5) - 1] += 1
        if nside[me] <= 15:
            nopen[me] += 1
            if li == 3: oline[me, 0] += 1
            elif li == 4: oline[me, 1] += 1
        if ao > 0: contact[me] += 1
        if ao > 0 and am == 0: attach[me] += 1
        if am > 0 and ao == 0: solid[me] += 1
        if am == 0 and ao == 0: lonely[me] += 1
        if nside[me] == 1:
            a = min(r, 18 - r); b = min(c, 18 - c)
            if a == 3 and b == 3: ftype[me, 0] += 1
            elif (a == 2 and b == 3) or (a == 3 and b == 2): ftype[me, 1] += 1
            elif a == 2 and b == 2: ftype[me, 2] += 1
            else: ftype[me, 3] += 1
        if i < 50: dcen[me] += max(abs(r - 9), abs(c - 9)); ncen[me] += 1
        if i >= n - 40 and n >= 80:
            nend[me] += 1
            if li <= 2: endl[me] += 1
        board[p] = me + 1
        ncap = 0
        while j < len(cmv) and cmv[j] == i:
            board[cpt[j]] = 0; ncap += 1; j += 1
        if ncap > 0:
            caprate[me] += 1; capst[me] += ncap; lost[1 - me] += ncap
            if ncap >= 3: capbig[me] += 1
            if ncap == 1 and prevcap == 1: ko[me] += 1
        prevcap = ncap; prevp = p; lastown[me] = p
    for s in range(2):
        k = max(nside[s], 1.0)
        out[s, 0] = tenuki[s] / max(nprev[s], 1.0); out[s, 1] = local[s] / max(nprev[s], 1.0); out[s, 2] = dprev[s] / max(nprev[s], 1.0); out[s, 3] = down[s] / max(nown[s], 1.0)
        for l in range(5): out[s, 4 + l] = line[s, l] / k
        out[s, 9] = oline[s, 0] / max(nopen[s], 1.0); out[s, 10] = oline[s, 1] / max(nopen[s], 1.0)
        out[s, 11] = contact[s] / k; out[s, 12] = attach[s] / k; out[s, 13] = solid[s] / k; out[s, 14] = lonely[s] / k
        out[s, 15] = caprate[s] / k; out[s, 16] = capst[s] / k; out[s, 17] = capbig[s] / k; out[s, 18] = lost[s] / k; out[s, 19] = ko[s] / k
        out[s, 20] = endl[s] / nend[s] if nend[s] > 0 else np.nan
        for t in range(4): out[s, 21 + t] = ftype[s, t]
        out[s, 25] = dcen[s] / max(ncen[s], 1.0)
        out[s, 26] = 1.0 if ((n + first) & 1) == s else 0.0


@numba.njit(parallel=True, cache=True)
def _all(keys, moves, mptr, cmv, cpt, cptr, first, setups, setup_len, out, err):
    for t in numba.prange(len(keys)):
        k = keys[t]; e = np.zeros(1, np.int64)
        _game(moves[mptr[k]:mptr[k + 1]], cmv[cptr[k]:cptr[k + 1]], cpt[cptr[k]:cptr[k + 1]], first[k], setups[k, :setup_len[k]], out[t], e)
        err[t] = e[0]


def compute(keys, root='data_proc/v11'):
    g = np.load(os.path.join(root, 'games.npz')); moves = np.load(os.path.join(root, 'moves.npy'), mmap_mode='r'); cmv = np.load(os.path.join(root, 'cap_move.npy'), mmap_mode='r'); cpt = np.load(os.path.join(root, 'cap_pt.npy'), mmap_mode='r')
    keys = np.asarray(keys, np.int64); hd = g['hd'].astype(np.int32)
    first = np.zeros(len(hd), np.int64); setups = np.zeros((len(hd), 9), np.int64); slen = np.zeros(len(hd), np.int64)
    for k in np.unique(keys):
        s, f = setup_first(int(hd[k])); first[k] = f; slen[k] = len(s); setups[k, :len(s)] = s
    out = np.zeros((len(keys), 2, NF), np.float32); err = np.zeros(len(keys), np.int64)
    _all(keys, np.asarray(moves), g['move_ptr'].astype(np.int64), np.asarray(cmv).astype(np.int64), np.asarray(cpt).astype(np.int64), g['cap_ptr'].astype(np.int64), first, setups, slen, out, err)
    return out, err, g['color'][keys].astype(int)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tables', nargs='*', default=[]); ap.add_argument('--out', default='data_proc/exp/sty'); ap.add_argument('--check', type=int, default=0); a = ap.parse_args()
    if a.check:
        t = pd.read_pickle('data_proc/kata_gamesA.pkl').sample(a.check, random_state=0); t0 = time.time(); out, err, col = compute(t['key'].values); print(f'{len(t)} games in {time.time() - t0:.1f}s; occupied-point errors {err.sum()} (games {int((err > 0).sum())})')
        assert (col == t['color'].values).all()
        d = pd.DataFrame(out[np.arange(len(t)), col], columns=NAMES); d['label'] = t['label'].values
        print(d.describe().T[['mean', 'std', 'min', 'max']].round(3).to_string())
        print('correlation with the label (target side):'); print(d.corr()['label'].drop('label').round(3).sort_values().to_string()); return
    os.makedirs(a.out, exist_ok=True)
    for tb in a.tables:
        t = pd.read_pickle(tb); t0 = time.time(); out, err, col = compute(t['key'].values); assert (col == t['color'].values).all(), tb
        tgt = out[np.arange(len(t)), col]; opp = out[np.arange(len(t)), 1 - col]
        for s, m in (('t', tgt), ('o', opp)):
            for i, nm in enumerate(NAMES): t[f'{s}_sty_{nm}'] = m[:, i]
        dst = os.path.join(a.out, os.path.basename(tb)); t.to_pickle(dst); print(f'{dst}: {len(t)} games, +{2 * NF} columns, replay errors {err.sum()}, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
