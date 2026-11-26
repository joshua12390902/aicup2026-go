"""Review 2026-11-16 (lens: harness vs test validity of m2). Label-free comparison of TRAINING games (md_p320.npz rows = hd <= 1, >= 40 moves) and TEST
games (md_test_p320.npz) in what the m2 tokens see: game length, plies 240-319, the end of the game; plus duplicate checks on long move prefixes.
Training games are reweighted to the test's handicap x colour mix (colour = the storing player's / the test player's colour).
Per ply range (2-39 / 40-239 / 240-319 / the last 8 plies of games with n <= 320) and side (the OPPONENT side = the side m2 scores; the storing/test player's
side = m2's context) the token features of midnet2_lib.Games.tokens that do not need the window: line height, Chebyshev distance to the previous move (d1) and to
the mover's previous move (d2), stones captured by the move, stones on the board, own / other stones within the 9x9 window. Statistic: total variation
distance (TVD) train vs test, against a null = TVD between the training sample and a random training subsample of the test's size (20 draws).
  python -I late_ply_cmp.py [NTRAIN=40000]"""
import os, sys, time
import numpy as np, pandas as pd
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, f'{R}/src')
from common import parse_moves, parse_handicap
t0 = time.time(); NTR = int(sys.argv[1]) if len(sys.argv) > 1 else 40000; rng = np.random.default_rng(0)
g = np.load(f'{R}/data_proc/v11/games.npz'); HD = g['hd']; NMV = g['n_moves']; COL = g['color']; PLY = g['player']
md = np.load(f'{R}/data_proc/exp/nbmid/md_p320.npz'); idx = md['idx']; ntr_cap = md['n'].astype(np.int64); G = len(idx)
assert (idx == np.flatnonzero((HD <= 1) & (NMV >= 40))).all()
mt = np.load(f'{R}/data_proc/exp/nbmid/md_test_p320.npz'); tkey = mt['key']; tcolopp = mt['col_opp'].astype(np.int64); MT = mt['M'].astype(np.int64); DT = mt['DEATH'].astype(np.int64); nte_cap = mt['n'].astype(np.int64)
# test games straight from the CSVs: full length, handicap, test player's colour
rows = {}
for f in ('public', 'private'):
    df = pd.read_csv(f'{R}/tests/rank_prediction_test_{f}.csv')
    for _, q in df.iterrows():
        c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1
        for k in range(1, int(q['num_games']) + 1): s = q[f'sgf_{k}']; rows[f'{q["question_id"]}#{k}'] = (len(parse_moves(s)), parse_handicap(s), c, len(_ := __import__('re').findall(r';[BW]\[', s)))
NT = len(tkey); te_n = np.array([rows[k][0] for k in tkey]); te_hd = np.array([rows[k][1] for k in tkey]); te_c = np.array([rows[k][2] for k in tkey]); te_raw = np.array([rows[k][3] for k in tkey])
assert (te_c == 1 - tcolopp).all() and (np.minimum(te_n, 320) == nte_cap).all()
tr_n = NMV[idx].astype(np.int64); tr_hd = HD[idx].astype(np.int64); tr_c = COL[idx].astype(np.int64)
cell_t = te_hd * 2 + te_c; cell = tr_hd * 2 + tr_c; wt = np.bincount(cell_t, minlength=4) / NT; wc = np.bincount(cell, minlength=4) / G; W = (wt / np.maximum(wc, 1e-12))[cell]   # training weights -> test mix
print(f'test games {NT} (raw ;B[/;W[ tags = parsed moves in {np.mean(te_raw == te_n):.4f} of games; any game at the 512 cap: test {np.mean(te_n >= 512):.4f} train {np.mean(tr_n >= 512):.4f})')
print(f'cells HD0-B/HD0-W/HD1-B/HD1-W: test {np.round(wt, 4)}, training {np.round(wc, 4)}')
def wq(x, w, qs):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w.sum(); return [x[o][np.searchsorted(cw, q)] for q in qs]
qs = [.05, .1, .25, .5, .75, .9, .95, .99]
print('\n=== game length (all plies; training reweighted to the test mix) ===')
print(f'   quantiles {qs}: training {wq(tr_n, W, qs)}  test {wq(te_n, np.ones(NT), qs)}')
for thr in (60, 100, 160, 240, 280, 320, 400):
    a = np.average(tr_n > thr, weights=W); b = np.mean(te_n > thr); se = np.sqrt(b * (1 - b) / NT); print(f'   share > {thr:3d}: training {a:.4f}  test {b:.4f}  diff {b - a:+.4f} +- {se:.4f}')
for c_ in range(4):
    m1 = cell == c_; m2 = cell_t == c_; print(f'   cell {["HD0-B", "HD0-W", "HD1-B", "HD1-W"][c_]}: mean length training {tr_n[m1].mean():.1f} test {te_n[m2].mean():.1f}; > 240 {np.mean(tr_n[m1] > 240):.4f} / {np.mean(te_n[m2] > 240):.4f}; > 320 {np.mean(tr_n[m1] > 320):.4f} / {np.mean(te_n[m2] > 320):.4f}')
# who played the last move (a game ends with a resignation / pass after the last recorded move): the storing / test player's side?
lt = ((tr_n - 1) % 2) == tr_c; lte = ((te_n - 1) % 2) == te_c
print(f'   last recorded move by the storing / test player: training {np.average(lt, weights=W):.4f}  test {lte.mean():.4f} +- {np.sqrt(lte.mean() * (1 - lte.mean()) / NT):.4f}')
# histogram of n (5-ply bins) TVD, with a null
def tvd(a, wa, b, bins): ha = np.histogram(a, bins, weights=wa)[0]; hb = np.histogram(b, bins)[0]; return .5 * np.abs(ha / ha.sum() - hb / hb.sum()).sum()
bins = np.r_[np.arange(40, 400, 10), 513]; obs = tvd(tr_n, W, te_n, bins); nul = [tvd(tr_n, W, tr_n[s_], bins) for s_ in [rng.choice(G, NT, p=W / W.sum()) for _ in range(20)]]
print(f'   TVD of the length histogram (10-ply bins): {obs:.4f}; null (training subsample of {NT}) {np.mean(nul):.4f} sd {np.std(nul):.4f}')
# ---- duplicate checks on long prefixes (the m2 input can memorise a whole game)
M_all = md['M']   # int16 [G, 320]
for L_ in (60, 120):
    okl = ntr_cap >= L_; A = np.ascontiguousarray(M_all[okl, :L_]); key = A.view(np.dtype((np.void, A.dtype.itemsize * L_))).ravel(); u, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    pls = PLY[idx][okl]; dup = cnt[inv] > 1; o = np.lexsort((pls, inv)); inv_o = inv[o]; pl_o = pls[o]; diffp = np.zeros(len(o), bool); same = inv_o[1:] == inv_o[:-1]; dpl = pl_o[1:] != pl_o[:-1]; diffp[1:] |= same & dpl; diffp[:-1] |= same & dpl
    Bt = np.ascontiguousarray(MT[nte_cap >= L_, :L_].astype(np.int16)); kt = Bt.view(np.dtype((np.void, 2 * L_))).ravel(); hit_t = np.isin(kt, key)
    print(f'   first {L_} plies identical: training games in a duplicated prefix {dup.mean():.5f} ({int(dup.sum())} of {int(okl.sum())}), of which with two different storing players {int(diffp.sum())}; test games with a training twin {int(hit_t.sum())} of {len(kt)}')
del M_all
# ---- token features per ply range and side
sub = np.sort(rng.choice(G, NTR, replace=False, p=None)); Mtr = md['M'][sub].astype(np.int64); Dtr = md['DEATH'][sub].astype(np.int64); n_s = ntr_cap[sub]; c_s = tr_c[sub]; W_s = W[sub]; del md
def feats(M, D, n, P=320):   # per (game, ply t in 2..P-1, t < n): dict of features [G, P] (-1 = no token)
    Gn = len(M); r, c = np.maximum(M, 0) // 19, np.maximum(M, 0) % 19; out = {k: np.full((Gn, P), -1, np.int64) for k in ('line', 'd1', 'd2', 'cap', 'stones', 'win_own', 'win_oth')}
    capc = np.zeros((Gn, P + 1), np.int64); dm = D < P; np.add.at(capc, (np.nonzero(dm)[0], D[dm]), 1)
    for t in range(2, P):
        v = t < n
        if not v.any(): continue
        gi = np.flatnonzero(v); rt, ct = r[gi, t], c[gi, t]; out['line'][gi, t] = np.minimum(np.minimum(rt, 18 - rt), np.minimum(ct, 18 - ct))
        for k_, q in (('d1', 1), ('d2', 2)): out[k_][gi, t] = np.minimum(np.maximum(np.abs(rt - r[gi, t - q]), np.abs(ct - c[gi, t - q])), 9)
        out['cap'][gi, t] = np.minimum(capc[gi, t], 3); al = D[gi, :t] >= t; out['stones'][gi, t] = al.sum(1) // 20
        inw = al & (np.abs(r[gi, :t] - rt[:, None]) <= 4) & (np.abs(c[gi, :t] - ct[:, None]) <= 4); par = (np.arange(t)[None, :] & 1) == (t & 1)
        out['win_own'][gi, t] = np.minimum((inw & par).sum(1), 15); out['win_oth'][gi, t] = np.minimum((inw & ~par).sum(1), 15)
    return out
Ftr = feats(Mtr, Dtr, n_s); Fte = feats(MT, DT, nte_cap); print(f'\n=== token features ({NTR} training games, {NT} test games; {time.time() - t0:.0f}s) ===')
ar = np.arange(320)[None, :]
def ranges(n, colside):   # masks [G, 320] per (range, side); side 'opp' = plies of the opponent's colour (1 - colside), 'ctx' = the storing / test player's plies
    own = (ar & 1) == colside[:, None]; base = (ar >= 2) & (ar < n[:, None]); last = (ar >= n[:, None] - 8) & (n[:, None] < 320)
    R_ = {'2-39': (ar < 40), '40-239': (ar >= 40) & (ar < 240), '240-319': (ar >= 240), 'last8(n<=320)': last}
    return {(rn, sd): base & rm & (own if sd == 'ctx' else ~own) for rn, rm in R_.items() for sd in ('opp', 'ctx')}
Rtr = ranges(n_s, c_s); Rte = ranges(nte_cap, te_c); Wtok = np.repeat(W_s[:, None], 320, 1)
res = []
for (rn, sd), mtr in Rtr.items():
    mte = Rte[(rn, sd)]; line = f'   {rn:14s} {sd}: tokens/game training {np.average(mtr.sum(1), weights=W_s):6.2f} test {mte.sum(1).mean():6.2f} |'
    for f in ('line', 'd1', 'd2', 'cap', 'stones', 'win_own', 'win_oth'):
        a = Ftr[f][mtr]; wa = Wtok[mtr]; b = Fte[f][mte]; V = int(max(a.max(), b.max())) + 2; bins = np.arange(-.5, V); ha = np.histogram(a, bins, weights=wa)[0]; hb = np.histogram(b, bins)[0]; obs = .5 * np.abs(ha / ha.sum() - hb / hb.sum()).sum()
        gsel = np.flatnonzero(mte.any(1)); nul = []   # null: a training subsample with the same number of GAMES as the test contributes here
        gtr = np.flatnonzero(mtr.any(1))
        for _ in range(20):
            s_ = rng.choice(gtr, min(len(gsel), len(gtr)), p=W_s[gtr] / W_s[gtr].sum()); hs = np.histogram(Ftr[f][s_][mtr[s_]], bins)[0]; nul.append(.5 * np.abs(ha / ha.sum() - hs / hs.sum()).sum())
        mean_tr = np.average(a, weights=wa); mean_te = b.mean(); line += f' {f} {mean_tr:.3f}/{mean_te:.3f} TVD {obs:.4f} (null {np.mean(nul):.4f}+-{np.std(nul):.4f})'; res.append((rn, sd, f, obs, np.mean(nul), np.std(nul), mean_tr, mean_te))
    print(line, flush=True)
z = pd.DataFrame(res, columns=['range', 'side', 'feat', 'tvd', 'null', 'null_sd', 'mean_train', 'mean_test']); z['z'] = (z['tvd'] - z['null']) / z['null_sd']
print('\nlargest excess TVD (z against the subsample null):'); print(z.sort_values('z', ascending=False).head(12).to_string(index=False, float_format=lambda v: f'{v:.4f}'))
z.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'late_ply_cmp.csv'), index=False); print(f'done ({time.time() - t0:.0f}s)')
