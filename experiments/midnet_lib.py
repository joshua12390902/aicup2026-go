"""E35b (2026-11-15): shared parts of the MIDDLE-GAME identity network (experiments/midnet.py; fused with the opening networks by experiments/idnet_nbfuse.py MID=<TAG>).
The opening networks (idnet3.py) read the first 40 plies as coordinates. This network reads a SET of the side's own moves of plies 41-240, each move as a token:
the local board window around the move before it is played (colours relative to the mover; the previous move and the mover's own previous move are marked) plus the
board-aware categorical factors of experiments/nbmid_feats.py (3x3 shape class, distance bins x line, 5x5 density x capture) and the ply bucket. No absolute
coordinates: with a random board symmetry per side in training the input carries style, not orientation. Transformer encoder over the tokens -> normalised
embedding -> cosine classifier over the labelled training players (CosFace). Player ids only, no rank labels.
The board before any ply is rebuilt on the GPU from the moves and the "death ply" of every stone (the ply of the move that captures it): a stone j is on the board
before ply t iff j < t and death_j >= t - no replay loop.
  python experiments/midnet_lib.py     builds data_proc/exp/nbmid/md_p240.npz (idx, M, DEATH, n) and md_test_p240.npz (key, col_opp, M, DEATH, n) and checks them"""
import os, sys, time, math
import numpy as np, torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ND = f'{ROOT}/data_proc/exp/nbmid'; P0, P1 = 40, 240; NS = P1 - P0
def death_plies(M, n, ev_g, ev_ply, ev_pt):   # M [G, P1] (ignored beyond n), capture events (game row, ply of the capturing move < P1, point) -> DEATH int16 [G, P1], 32767 = never captured
    G = len(M); ok = np.arange(P1)[None, :] < n[:, None]; gs, js = np.nonzero(ok); key = (gs.astype(np.int64) * 361 + M[gs, js]) * 1024 + js; o = np.argsort(key); key = key[o]; gs, js = gs[o], js[o]
    pos = np.searchsorted(key, (ev_g.astype(np.int64) * 361 + ev_pt) * 1024 + ev_ply) - 1; assert (pos >= 0).all() and (key[pos] // 1024 == ev_g.astype(np.int64) * 361 + ev_pt).all(), 'capture without a stone'
    assert len(np.unique(pos)) == len(pos), 'a stone captured twice'; D = np.full((G, P1), 32767, np.int16); D[gs[pos], js[pos]] = ev_ply; return D
def build():
    sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/experiments'); from common import replay_captures, game_planes_all; from nbmid_feats import test_games
    g = np.load(f'{ROOT}/data_proc/v11/games.npz'); mv = np.load(f'{ROOT}/data_proc/v11/moves.npy', mmap_mode='r'); cm = np.load(f'{ROOT}/data_proc/v11/cap_move.npy', mmap_mode='r'); cp = np.load(f'{ROOT}/data_proc/v11/cap_pt.npy', mmap_mode='r'); t0 = time.time()
    idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= 40)); G = len(idx); mp = g['move_ptr']; cpp = g['cap_ptr']; MM = np.full((G, P1), -1, np.int16); DD = np.full((G, P1), 32767, np.int16); NN = np.minimum(g['n_moves'][idx].astype(np.int64), P1)
    for c0 in range(0, G, 100000):
        gi = idx[c0:c0 + 100000]; Gc = len(gi); n = NN[c0:c0 + Gc]; off = np.arange(P1)[None, :]; ok = off < n[:, None]; M = np.zeros((Gc, P1), np.int64); M[ok] = np.asarray(mv[(mp[gi][:, None] + off)[ok]])
        cnt = (cpp[gi + 1] - cpp[gi]).astype(np.int64); rep = np.repeat(np.arange(Gc), cnt); ev = cpp[gi][rep] + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)); ei = np.asarray(cm[ev]).astype(np.int64); eq = np.asarray(cp[ev]).astype(np.int64); k = ei < P1
        DD[c0:c0 + Gc] = death_plies(M, n, rep[k], ei[k], eq[k]); M[~ok] = -1; MM[c0:c0 + Gc] = M; print(f'  training games {c0 + Gc}/{G}  ({time.time() - t0:.0f}s)', flush=True)
    np.savez(f'{ND}/md_p240.npz', idx=idx, M=MM, DEATH=DD, n=NN.astype(np.int16))
    rows = test_games(); NT = len(rows); n = np.array([min(len(r_[1]), P1) for r_ in rows]); M = np.zeros((NT, P1), np.int64); EV = []
    for i, r_ in enumerate(rows):
        M[i, :n[i]] = r_[1][:n[i]]; EV += [(i, pi, pt) for (pi, pt) in replay_captures(r_[1][:n[i]])]
    EV = np.array(EV, np.int64).reshape(-1, 3); DT = death_plies(M, n, EV[:, 0], EV[:, 1], EV[:, 2]); MT = M.copy(); MT[np.arange(P1)[None, :] >= n[:, None]] = -1
    np.savez(f'{ND}/md_test_p240.npz', key=np.array([r_[0] for r_ in rows]), col_opp=np.array([r_[2] for r_ in rows]), M=MT.astype(np.int16), DEATH=DT, n=n.astype(np.int16)); print(f'saved md_p240.npz ({G} games) and md_test_p240.npz ({NT} games)  ({time.time() - t0:.0f}s)', flush=True)
    # check: the board before ply t rebuilt from (M, DEATH) equals the reference replay
    r = np.random.default_rng(0); bad = tot = 0
    for k in r.choice(G, 300, replace=False):
        gi = idx[k]; a, b = mp[gi], mp[gi + 1]; c, d = cpp[gi], cpp[gi + 1]; Mv = np.asarray(mv[a:b]); t = int(r.integers(P0, NN[k])); alive = DD[k, :t] >= t; st = MM[k, :t][alive].astype(int); par = (np.arange(t)[alive] & 1) == (t & 1)
        own = np.zeros(361, np.uint8); opp = np.zeros(361, np.uint8); own[st[par]] = 1; opp[st[~par]] = 1; ref = game_planes_all(Mv, np.asarray(cm[c:d]), np.asarray(cp[c:d]), 0, np.array([t - 1]))[0]; tot += 1; bad += int(not ((ref[1].ravel() == own).all() and (ref[0].ravel() == opp).all()))
    print(f'CHECK training: boards before a random ply in 40..239 differ from the reference replay in {bad} of {tot} positions')
    bad = tot = 0
    for k in r.choice(NT, 150, replace=False):
        Mv = rows[k][1]; ev = replay_captures(Mv); t = int(r.integers(P0, n[k])); alive = DT[k, :t] >= t; st = MT[k, :t][alive].astype(int); par = (np.arange(t)[alive] & 1) == (t & 1); own = np.zeros(361, np.uint8); opp = np.zeros(361, np.uint8); own[st[par]] = 1; opp[st[~par]] = 1
        ref = game_planes_all(Mv, np.array([e_[0] for e_ in ev], np.int64), np.array([e_[1] for e_ in ev], np.int64), 0, np.array([t - 1]))[0]; tot += 1; bad += int(not ((ref[1].ravel() == own).all() and (ref[0].ravel() == opp).all()))
    print(f'CHECK test: {bad} of {tot} positions differ')
class Boards:
    """Moves and death plies of a set of games on the GPU; windows(rows, t) -> local windows [B, K, WIN*WIN] with codes 0 empty, 1 mover's stones, 2 other stones,
    3 off the board, 4 the previous move (other side), 5 the mover's own previous move (if still on the board)."""
    def __init__(s, M, DEATH, win=9, dev='cuda'):
        s.hw = win // 2; s.pw = 19 + 2 * s.hw; M = np.asarray(M).astype(np.int64); pp = np.where(M >= 0, (M // 19 + s.hw) * s.pw + (M % 19 + s.hw), 0); s.PP = torch.tensor(pp.astype(np.int16), device=dev); s.D = torch.tensor(np.asarray(DEATH), device=dev)
        b = np.full((s.pw, s.pw), 3, np.uint8); b[s.hw:s.hw + 19, s.hw:s.hw + 19] = 0; s.border = torch.tensor(b.ravel(), device=dev); s.offs = torch.tensor([dr * s.pw + dc for dr in range(-s.hw, s.hw + 1) for dc in range(-s.hw, s.hw + 1)], device=dev)
        s.j = torch.arange(P1, device=dev); w = win; ii = np.arange(w * w).reshape(w, w); s.perm = torch.tensor(np.stack([np.ascontiguousarray(np.rot90(ii, k) if f == 0 else np.fliplr(np.rot90(ii, k))).ravel() for f in (0, 1) for k in range(4)]), device=dev)   # the 8 board symmetries as permutations of the window cells
    @torch.no_grad()
    def windows(s, rows, t, sym=None):   # rows [B] game rows, t [B, K] plies (>= 2; entries of padded tokens may be any valid ply), sym [B] symmetry index 0..7 or None
        B, K = t.shape; pp = s.PP[rows].long(); dd = s.D[rows]; tt = t[:, :, None]; alive = (s.j[None, None, :] < tt) & (dd[:, None, :] >= tt); own = (s.j[None, None, :] & 1) == (tt & 1)
        idx = torch.where(alive, pp[:, None, :].expand(B, K, P1), 0).view(B * K, P1); val = torch.where(alive, torch.where(own, 1, 2), 3).to(torch.uint8).view(B * K, P1)
        board = s.border[None, :].repeat(B * K, 1); board.scatter_(1, idx, val); c1 = pp.gather(1, t - 1).view(-1, 1); board.scatter_(1, c1, torch.full_like(c1, 4, dtype=torch.uint8))
        a2 = (dd.gather(1, t - 2) >= t).view(-1, 1); c2 = torch.where(a2, pp.gather(1, t - 2).view(-1, 1), 0); board.scatter_(1, c2, torch.where(a2, 5, 3).to(torch.uint8))
        w = board.gather(1, pp.gather(1, t).view(-1, 1) + s.offs[None, :]).view(B, K, -1)
        return w if sym is None else w.gather(2, s.perm[sym][:, None, :].expand(B, K, -1))
class MidNet(nn.Module):
    def __init__(s, NP, V, D=256, NL=4, win=9, hid=768, drop=0.1):   # V = dict factor -> number of classes (nbmid_feats.py)
        super().__init__(); s.win, s.fact = win, list(V); s.cell = nn.EmbeddingBag(6 * win * win, hid, mode='sum'); s.register_buffer('coff', 6 * torch.arange(win * win), persistent=False)
        s.fe = nn.ModuleDict({f: nn.Embedding(V[f] + 1, hid) for f in V}); s.pe = nn.Embedding(NS // 8 + 1, hid); s.tok = nn.Sequential(nn.LayerNorm(hid), nn.GELU(), nn.Linear(hid, D)); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, drop, batch_first=True, norm_first=True), NL, enable_nested_tensor=False); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
        for e_ in [s.cell, s.pe] + list(s.fe.values()): nn.init.normal_(e_.weight, std=.02)
    def emb(s, win, feats, slot, valid, c):   # win [B, K, cells] codes, feats dict factor -> [B, K] (-1 = none), slot [B, K] (0..199), valid [B, K] bool, c [B] colour of the side
        B, K, C = win.shape; h = s.cell((win.long() + s.coff[None, None, :]).view(B * K, C)).view(B, K, -1)
        for f in s.fact: h = h + s.fe[f](feats[f].long() + 1)
        h = s.tok(h + s.pe(slot // 8)); h = s.enc(torch.cat([s.cls(c)[:, None], h], 1), src_key_padding_mask=torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=win.device), ~valid], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    def logits(s, e): return e @ nn.functional.normalize(s.W, dim=1).T.to(e.dtype)
def side_tokens(X, bd, rows, c, K=None, gen=None):
    """Tokens of the sides (game rows, colour c): the side's own moves among the slots 0..199 (slot s = ply 40 + s, own slots have the parity of c).
    K = None: all 100 own slots (padded ones flagged invalid); K: a random subset of K own moves per side (training).  X = dict factor -> [G, 200] int16 (-1 = no move).
    Returns slot [B, k], valid [B, k], feats dict."""
    B = len(rows); ar = 2 * torch.arange(100, device=rows.device); sl = c[:, None] + ar[None, :]; ok = X[next(iter(X))][rows].gather(1, sl) >= 0
    if K is not None:
        r = torch.rand((B, 100), device=rows.device, generator=gen); r[~ok] = -1; tk = r.topk(K, 1); sl = sl.gather(1, tk.indices); ok = tk.values >= 0
    return sl, ok, {f: X[f][rows].gather(1, sl) for f in X}
@torch.no_grad()
def mid_logp(model, X, bd, rows, c, scale=30., temp=1.0, bs=1024):   # log player posterior of the middle-game network for sides (rows, c): all own moves, no symmetry
    model.eval(); out = []
    for b in range(0, len(rows), bs):
        r = rows[b:b + bs]; cc = c[b:b + bs]; sl, ok, fe = side_tokens(X, bd, r, cc); t = torch.where(ok, sl + P0, P0 - 1).long()   # padded tokens: any ply that exists in every game (39); they are masked
        with torch.autocast('cuda', dtype=torch.bfloat16): e = model.emb(bd.windows(r, t), fe, sl, ok, cc)
        z = model.logits(e.float()); lp = torch.log_softmax(scale * z / temp, 1); lp[~ok.any(1)] = -math.log(lp.shape[1]); out.append(lp)   # cosines in fp32 (review 2026-11-15: bf16 quantises the logits by about 0.1 at scale 30); a side without any middle-game move: uniform
    return torch.cat(out)
if __name__ == '__main__': os.makedirs(ND, exist_ok=True); build()
