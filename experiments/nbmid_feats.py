"""E35 (2026-11-15, design panel "boardaware" stage 0): board-aware features of every move in plies 41-240 (0-based 40..239), for the middle-game naive-Bayes
player model that is fused onto the opening identity networks (experiments/idnet_nbfuse.py). Player ids only are ever attached to these features - no rank labels.
Per game x ply slot (both sides; the side of a slot is its parity), computed by one vectorised replay (captures from the stored capture events):
  shp  D4-canonical 3x3 pattern around the move BEFORE it is played, colours relative to the mover (0 empty, 1 own, 2 other, 3 edge): 0..n_can-1, uint16, 65535 = no move
  geo  Chebyshev distance bin to the previous move (6) x to the mover's own previous move (6) x line height (5): 0..179, int16, -1 = no move
  den  own stones (0..6+) x other stones (0..6+) in the 5x5 window x "this move captures" (2): 0..97, int16, -1 = no move
Training games: all games with handicap <= 1 and >= 40 moves (the rows of experiments/idnet_lib.load_games(40)); captures from data_proc/v11/cap_move.npy / cap_pt.npy.
Test games: the 10,000 games of the two test files in the order of idnet_lib.test_rows; captures from src/common.replay_captures. The SAME function builds both.
  python experiments/nbmid_feats.py            -> data_proc/exp/nbmid/feats_p240.npz (idx, shp, geo, den, n_can), feats_test_p240.npz (key, col_opp, shp, geo, den)
  CHECK=1 python experiments/nbmid_feats.py    -> also compares 600 training positions and 300 test positions with a reference replay (src/common.game_planes_all)
Derived from the design agent's scratch nbfeat.py / test_transfer.py (research/research_notes/2026-11-15_design_identification_v2/scripts/boardaware/)."""
import os, sys, time
import numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); OUT = f'{R}/data_proc/exp/nbmid'; P0, P1 = 40, 240; NS = P1 - P0
nbrc = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
def _tf(k, r, c):
    for _ in range(k % 4): r, c = c, -r
    if k >= 4: c = -c
    return r, c
def canon_table():   # 4^8 raw 3x3 codes -> id of the D4 class
    perms = [[nbrc.index(_tf(k, r, c)) for (r, c) in nbrc] for k in range(8)]; codes = np.arange(4 ** 8); dig = (codes[:, None] // (4 ** np.arange(8))[None, :]) % 4; can = np.full(4 ** 8, 1 << 30)
    for pm in perms:
        nd = np.zeros_like(dig); nd[:, pm] = dig; can = np.minimum(can, (nd * (4 ** np.arange(8))[None, :]).sum(1))
    uc, can_id = np.unique(can, return_inverse=True); return len(uc), can_id
W = 23; nb8 = np.array([dr * W + dc for dr, dc in nbrc]); nb24 = np.array([dr * W + dc for dr in range(-2, 3) for dc in range(-2, 3) if (dr, dc) != (0, 0)])
pad = lambda p: (p // 19 + 2) * W + (p % 19 + 2)
border = np.ones((W, W), np.int8) * 3; border[2:21, 2:21] = 0; border = border.ravel()
def dbin(d): return np.select([d <= 1, d == 2, d == 3, d <= 5, d <= 9], [0, 1, 2, 3, 4], 5)
def features(M, n, ev_g, ev_ply, ev_pt, can_id):
    """M [G, P1] moves (0..360; anything beyond n is ignored), n [G] moves available (capped at P1), capture events (game row, ply of the capturing move, captured point)
    with ply < P1.  Returns SHP uint16 [G, NS], GEO int16, DEN int16."""
    G = len(M); ok = np.arange(P1)[None, :] < n[:, None]; o = np.argsort(ev_ply, kind='stable'); ev_g, ev_ply, ev_pt = ev_g[o], ev_ply[o], ev_pt[o]; bnd = np.searchsorted(ev_ply, np.arange(P1 + 1))
    capf = np.zeros((G, P1), bool); capf[ev_g, ev_ply] = True; B = np.tile(border, (G, 1)); PP = pad(M); r_, c_ = M // 19, M % 19
    SHP = np.full((G, NS), 65535, np.uint16); GEO = np.full((G, NS), -1, np.int16); DEN = np.full((G, NS), -1, np.int16); p4 = (4 ** np.arange(8))[None, :]
    for t in range(P1):
        a = np.flatnonzero(ok[:, t])
        if t >= P0 and len(a):
            p = PP[a, t]; me = 1 + (t & 1); nb = B[a[:, None], p[:, None] + nb8[None, :]]; rel = np.where(nb == 0, 0, np.where(nb == 3, 3, np.where(nb == me, 1, 2))); s = t - P0
            SHP[a, s] = can_id[(rel * p4).sum(1)]; w = B[a[:, None], p[:, None] + nb24[None, :]]
            DEN[a, s] = (np.minimum((w == me).sum(1), 6) * 7 + np.minimum((w == 3 - me).sum(1), 6)) * 2 + capf[a, t]
            d1 = np.maximum(np.abs(r_[a, t] - r_[a, t - 1]), np.abs(c_[a, t] - c_[a, t - 1])); d2 = np.maximum(np.abs(r_[a, t] - r_[a, t - 2]), np.abs(c_[a, t] - c_[a, t - 2]))
            ln = np.minimum(np.minimum(r_[a, t], 18 - r_[a, t]), np.minimum(c_[a, t], 18 - c_[a, t])); GEO[a, s] = (dbin(d1) * 6 + dbin(d2)) * 5 + np.minimum(ln, 4)
        B[a, PP[a, t]] = 1 + (t & 1); e0, e1 = bnd[t], bnd[t + 1]
        if e1 > e0: B[ev_g[e0:e1], pad(ev_pt[e0:e1])] = 0
    return SHP, GEO, DEN
def train_features(can_id, lim=0, chunk=50000):
    g = np.load(f'{R}/data_proc/v11/games.npz'); mv = np.load(f'{R}/data_proc/v11/moves.npy', mmap_mode='r'); cm_all = np.load(f'{R}/data_proc/v11/cap_move.npy', mmap_mode='r'); cp_all = np.load(f'{R}/data_proc/v11/cap_pt.npy', mmap_mode='r')
    idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= 40)); idx = idx[:lim] if lim else idx; G = len(idx); mp = g['move_ptr']; cpp = g['cap_ptr']; nmov = g['n_moves']; S, Ge, D = [], [], []; t0 = time.time()
    for c0 in range(0, G, chunk):
        gi = idx[c0:c0 + chunk]; Gc = len(gi); n = np.minimum(nmov[gi].astype(np.int64), P1); off = np.arange(P1)[None, :]; ok = off < n[:, None]; M = np.zeros((Gc, P1), np.int64); M[ok] = np.asarray(mv[(mp[gi][:, None] + off)[ok]])
        cnt = (cpp[gi + 1] - cpp[gi]).astype(np.int64); rep = np.repeat(np.arange(Gc), cnt); tot = int(cnt.sum()); ev = cpp[gi][rep] + (np.arange(tot) - np.repeat(np.cumsum(cnt) - cnt, cnt))
        eply = np.asarray(cm_all[ev]).astype(np.int64); ept = np.asarray(cp_all[ev]).astype(np.int64); keep = eply < P1; s_, g_, d_ = features(M, n, rep[keep], eply[keep], ept[keep], can_id); S.append(s_); Ge.append(g_); D.append(d_)
        print(f'  training games {c0 + Gc}/{G}  ({time.time() - t0:.0f}s)', flush=True)
    return idx, np.concatenate(S), np.concatenate(Ge), np.concatenate(D)
def test_games():   # the games of experiments/idnet_lib.test_rows, in the same order: (key, moves, colour of the OPPONENT side)
    import pandas as pd
    sys.path.insert(0, f'{R}/src'); from common import parse_moves, parse_handicap
    rows = []
    for f in ('public', 'private'):
        df = pd.read_csv(f'{R}/tests/rank_prediction_test_{f}.csv')
        for _, q in df.iterrows():
            c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1; assert all(str(q[f'color_{k}']).strip().upper()[:1] == str(q['color_1']).strip().upper()[:1] for k in range(1, int(q['num_games']) + 1)), 'a question with mixed colours'
            for k in range(1, int(q['num_games']) + 1): s = q[f'sgf_{k}']; assert parse_handicap(s) <= 1; rows.append((f'{q["question_id"]}#{k}', parse_moves(s).astype(np.int64), 1 - c))
    return rows
def test_features(can_id):
    sys.path.insert(0, f'{R}/src'); from common import replay_captures
    rows = test_games(); NT = len(rows); n = np.array([min(len(r_[1]), P1) for r_ in rows]); M = np.zeros((NT, P1), np.int64); EV = []
    for i, r_ in enumerate(rows):
        M[i, :n[i]] = r_[1][:n[i]]; EV += [(i, pi, pt) for (pi, pt) in replay_captures(r_[1][:n[i]])]
    EV = np.array(EV, np.int64).reshape(-1, 3); s_, g_, d_ = features(M, n, EV[:, 0], EV[:, 1], EV[:, 2], can_id); return np.array([r_[0] for r_ in rows]), np.array([r_[2] for r_ in rows]), s_, g_, d_, rows
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); t0 = time.time(); n_can, can_id = canon_table(); print(f'canonical 3x3 classes {n_can}', flush=True)
    key, oc, ts, tg, td, rows = test_features(can_id); np.savez(f'{OUT}/feats_test_p240.npz', key=key, col_opp=oc, shp=ts, geo=tg, den=td, n_can=n_can)
    print(f'test games {len(key)}: slots with a move {np.mean(tg >= 0):.3f}; saved feats_test_p240.npz  ({time.time() - t0:.0f}s)', flush=True)
    idx, S, Ge, D = train_features(can_id, int(os.environ.get('LIM', '0'))); assert ((S == 65535) == (Ge < 0)).all() and ((Ge < 0) == (D < 0)).all()
    if not os.environ.get('LIM'): np.savez(f'{OUT}/feats_p240.npz', idx=idx, shp=S, geo=Ge, den=D, n_can=n_can)
    print(f'training games {len(idx)}: slots with a move {np.mean(Ge >= 0):.3f} (test {np.mean(tg >= 0):.3f}); mean of the class ids train / test: shp {S[Ge >= 0].mean():.1f} / {ts[tg >= 0].mean():.1f}, geo {Ge[Ge >= 0].mean():.2f} / {tg[tg >= 0].mean():.2f}, den {D[D >= 0].mean():.2f} / {td[td >= 0].mean():.2f}  ({time.time() - t0:.0f}s)', flush=True)
    if os.environ.get('CHECK') == '1':   # reference replay: the board before move t from src/common.game_planes_all (planes of the mover of t-1: [0] own, [1] other)
        sys.path.insert(0, f'{R}/src'); from common import game_planes_all, replay_captures
        g = np.load(f'{R}/data_proc/v11/games.npz'); mv = np.load(f'{R}/data_proc/v11/moves.npy', mmap_mode='r'); cm = np.load(f'{R}/data_proc/v11/cap_move.npy', mmap_mode='r'); cp = np.load(f'{R}/data_proc/v11/cap_pt.npy', mmap_mode='r'); r = np.random.default_rng(0)
        def ref(Mv, cmv, cpt, t):   # -> (canonical shape id, density code // 2) of move t
            pl = game_planes_all(Mv, cmv, cpt, 0, np.array([t - 1]))[0]; me_b, op_b = pl[1], pl[0]; rr, cc = divmod(int(Mv[t]), 19); code = 0; own = 0; opp = 0
            for k, (dr, dc) in enumerate(nbrc):
                r2, c2 = rr + dr, cc + dc; v = 3 if not (0 <= r2 < 19 and 0 <= c2 < 19) else (1 if me_b[r2, c2] else (2 if op_b[r2, c2] else 0)); code += v * 4 ** k
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    r2, c2 = rr + dr, cc + dc
                    if (dr, dc) != (0, 0) and 0 <= r2 < 19 and 0 <= c2 < 19: own += int(me_b[r2, c2]); opp += int(op_b[r2, c2])
            return int(can_id[code]), min(own, 6) * 7 + min(opp, 6)
        bad = tot = 0
        for k in r.choice(len(idx), 200, replace=False):
            gi = idx[k]; a, b = g['move_ptr'][gi], g['move_ptr'][gi + 1]; c, d = g['cap_ptr'][gi], g['cap_ptr'][gi + 1]; Mv = np.asarray(mv[a:b]); cmv = np.asarray(cm[c:d]); cpt = np.asarray(cp[c:d])
            for t in r.choice(np.arange(P0, min(len(Mv), P1)), 3):
                e = ref(Mv, cmv, cpt, int(t)); tot += 1; bad += int(e != (int(S[k, t - P0]), int(D[k, t - P0]) // 2))
        print(f'CHECK training: {bad} mismatches of {tot} positions (shape id and 5x5 counts against the reference replay)')
        bad = tot = 0
        for k in r.choice(len(rows), 100, replace=False):
            Mv = rows[k][1]; ev = replay_captures(Mv); cmv = np.array([e_[0] for e_ in ev], np.int64); cpt = np.array([e_[1] for e_ in ev], np.int64)
            for t in r.choice(np.arange(P0, min(len(Mv), P1)), 3):
                e = ref(Mv, cmv, cpt, int(t)); tot += 1; bad += int(e != (int(ts[k, t - P0]), int(td[k, t - P0]) // 2))
        print(f'CHECK test: {bad} mismatches of {tot} positions')
