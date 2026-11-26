"""E35c (2026-11-15 night): second version of the board-aware identity network (first version: midnet_lib.py / midnet.py, tag m1, plies 41-240, factor features
from experiments/nbmid_feats.py). The first pilot showed (PLAN 23:30): the network is under-fitted at 256x4 / 20 epochs, and accuracy rises steadily with the
number of moves it reads (32 / 64 / 80 / all <= 100 moves: 6.6 / 13.8 / 15.7 / 17.6% top-1). Changes:
  - every token feature is computed on the GPU from the moves and the stone death plies alone (no feature files): local window (codes 0 empty, 1 mover's stones,
    2 other stones, 3 off the board, 4..7 = the stones of the last four moves t-1 .. t-4 while still on the board), Chebyshev distance to the previous move and to
    the mover's own previous move (0..9+), line height (0..9), number of stones the move captures (0..3+), ply bucket (ply // 8);
  - any ply range: the side's own moves of plies 2 .. P-1 (default P = 320: the opening and the late middle game / endgame are tokens too);
  - larger / deeper options. Still no absolute coordinates (one random board symmetry per side in training), player ids only, cross-fitted by GAME fold.
  python experiments/midnet2_lib.py [P=320]     builds data_proc/exp/nbmid/md_p<P>.npz (idx, M, DEATH, n) and md_test_p<P>.npz (key, col_opp, M, DEATH, n) and checks them"""
import os, sys, time, math
import numpy as np, torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); ND = f'{ROOT}/data_proc/exp/nbmid'; NC = 8
def death_plies(M, n, ev_g, ev_ply, ev_pt, P):   # as midnet_lib.death_plies, for P plies
    G = len(M); ok = np.arange(P)[None, :] < n[:, None]; gs, js = np.nonzero(ok); key = (gs.astype(np.int64) * 361 + M[gs, js]) * 1024 + js; o = np.argsort(key); key = key[o]; gs, js = gs[o], js[o]
    pos = np.searchsorted(key, (ev_g.astype(np.int64) * 361 + ev_pt) * 1024 + ev_ply) - 1; assert (pos >= 0).all() and (key[pos] // 1024 == ev_g.astype(np.int64) * 361 + ev_pt).all(), 'capture without a stone'
    assert len(np.unique(pos)) == len(pos), 'a stone captured twice'; D = np.full((G, P), 32767, np.int16); D[gs[pos], js[pos]] = ev_ply; return D
def build(P):
    sys.path.insert(0, f'{ROOT}/src'); sys.path.insert(0, f'{ROOT}/experiments'); from common import replay_captures, game_planes_all; from nbmid_feats import test_games
    assert P < 1024; g = np.load(f'{ROOT}/data_proc/v11/games.npz'); mv = np.load(f'{ROOT}/data_proc/v11/moves.npy', mmap_mode='r'); cm = np.load(f'{ROOT}/data_proc/v11/cap_move.npy', mmap_mode='r'); cp = np.load(f'{ROOT}/data_proc/v11/cap_pt.npy', mmap_mode='r'); t0 = time.time()
    idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= 40)); G = len(idx); mp = g['move_ptr']; cpp = g['cap_ptr']; MM = np.full((G, P), -1, np.int16); DD = np.full((G, P), 32767, np.int16); NN = np.minimum(g['n_moves'][idx].astype(np.int64), P)
    for c0 in range(0, G, 100000):
        gi = idx[c0:c0 + 100000]; Gc = len(gi); n = NN[c0:c0 + Gc]; off = np.arange(P)[None, :]; ok = off < n[:, None]; M = np.zeros((Gc, P), np.int64); M[ok] = np.asarray(mv[(mp[gi][:, None] + off)[ok]])
        cnt = (cpp[gi + 1] - cpp[gi]).astype(np.int64); rep = np.repeat(np.arange(Gc), cnt); ev = cpp[gi][rep] + (np.arange(int(cnt.sum())) - np.repeat(np.cumsum(cnt) - cnt, cnt)); ei = np.asarray(cm[ev]).astype(np.int64); eq = np.asarray(cp[ev]).astype(np.int64); k = ei < P
        DD[c0:c0 + Gc] = death_plies(M, n, rep[k], ei[k], eq[k], P); M[~ok] = -1; MM[c0:c0 + Gc] = M; print(f'  training games {c0 + Gc}/{G}  ({time.time() - t0:.0f}s)', flush=True)
    np.savez(f'{ND}/md_p{P}.npz', idx=idx, M=MM, DEATH=DD, n=NN.astype(np.int16))
    rows = test_games(); NT = len(rows); n = np.array([min(len(r_[1]), P) for r_ in rows]); M = np.zeros((NT, P), np.int64); EV = []
    for i, r_ in enumerate(rows):
        M[i, :n[i]] = r_[1][:n[i]]; EV += [(i, pi, pt) for (pi, pt) in replay_captures(r_[1][:n[i]])]
    EV = np.array(EV, np.int64).reshape(-1, 3); DT = death_plies(M, n, EV[:, 0], EV[:, 1], EV[:, 2], P); MT = M.copy(); MT[np.arange(P)[None, :] >= n[:, None]] = -1
    np.savez(f'{ND}/md_test_p{P}.npz', key=np.array([r_[0] for r_ in rows]), col_opp=np.array([r_[2] for r_ in rows]), M=MT.astype(np.int16), DEATH=DT, n=n.astype(np.int16)); print(f'saved md_p{P}.npz ({G} games) and md_test_p{P}.npz ({NT} games); share of games with more than 240 plies: training {np.mean(g["n_moves"][idx] > 240):.3f}, test {np.mean([len(r_[1]) > 240 for r_ in rows]):.3f}  ({time.time() - t0:.0f}s)', flush=True)
    r = np.random.default_rng(0); bad = tot = 0   # check: the board before a random ply rebuilt from (M, DEATH) equals the reference replay
    for k in r.choice(G, 300, replace=False):
        gi = idx[k]; a, b = mp[gi], mp[gi + 1]; c, d = cpp[gi], cpp[gi + 1]; Mv = np.asarray(mv[a:b]); t = int(r.integers(2, NN[k])); alive = DD[k, :t] >= t; st = MM[k, :t][alive].astype(int); par = (np.arange(t)[alive] & 1) == (t & 1)
        own = np.zeros(361, np.uint8); opp = np.zeros(361, np.uint8); own[st[par]] = 1; opp[st[~par]] = 1; ref = game_planes_all(Mv, np.asarray(cm[c:d]), np.asarray(cp[c:d]), 0, np.array([t - 1]))[0]; tot += 1; bad += int(not ((ref[1].ravel() == own).all() and (ref[0].ravel() == opp).all()))
    print(f'CHECK training: boards before a random ply in 2..{P - 1} differ from the reference replay in {bad} of {tot} positions')
    bad = tot = 0
    for k in r.choice(NT, 150, replace=False):
        Mv = rows[k][1]; ev = replay_captures(Mv); t = int(r.integers(2, n[k])); alive = DT[k, :t] >= t; st = MT[k, :t][alive].astype(int); par = (np.arange(t)[alive] & 1) == (t & 1); own = np.zeros(361, np.uint8); opp = np.zeros(361, np.uint8); own[st[par]] = 1; opp[st[~par]] = 1
        ref = game_planes_all(Mv, np.array([e_[0] for e_ in ev], np.int64), np.array([e_[1] for e_ in ev], np.int64), 0, np.array([t - 1]))[0]; tot += 1; bad += int(not ((ref[1].ravel() == own).all() and (ref[0].ravel() == opp).all()))
    print(f'CHECK test: {bad} of {tot} positions differ')
class Games:
    """Moves and death plies of a set of games on the GPU. tokens(rows, t, sym) -> dict of per-token inputs for the moves at plies t [B, K] (2 <= t < n).
    The window of a token is filled directly from the stones that are on the board before ply t AND inside the window (no full board is built)."""
    def __init__(s, M, DEATH, n, win=9, dev='cuda'):
        M = np.asarray(M).astype(np.int64); s.P = M.shape[1]; s.win = win; s.hw = win // 2; s.M = torch.tensor(M.astype(np.int16), device=dev); s.R = torch.tensor((np.maximum(M, 0) // 19).astype(np.int16), device=dev); s.C = torch.tensor((np.maximum(M, 0) % 19).astype(np.int16), device=dev)
        s.D = torch.tensor(np.asarray(DEATH), device=dev); s.n = torch.tensor(np.asarray(n).astype(np.int64), device=dev); s.j = torch.arange(s.P, device=dev, dtype=torch.int16)
        rr, cc = np.divmod(np.arange(361), 19); d = np.arange(-s.hw, s.hw + 1); off = ((rr[:, None, None] + d[None, :, None] < 0) | (rr[:, None, None] + d[None, :, None] > 18) | (cc[:, None, None] + d[None, None, :] < 0) | (cc[:, None, None] + d[None, None, :] > 18))
        s.offb = torch.tensor(np.where(off, 3, 0).astype(np.uint8).reshape(361, win * win), device=dev)   # [point, cells]: 3 = off the board
        ii = np.arange(win * win).reshape(win, win); s.perm = torch.tensor(np.stack([np.ascontiguousarray(np.rot90(ii, k) if f == 0 else np.fliplr(np.rot90(ii, k))).ravel() for f in (0, 1) for k in range(4)]), device=dev)
        s.nslot = s.P // 2 - 1; s.ar = 2 * torch.arange(1, s.nslot + 1, device=dev)   # own plies of a side of colour c: c + 2, c + 4, ..., c + P - 2
    def slots(s, rows, c, K=None, gen=None):   # -> t [B, k] plies, ok [B, k]; K = None: all own plies (invalid ones flagged), K: a random subset of K valid own plies per side
        t = c[:, None] + s.ar[None, :]; ok = t < s.n[rows][:, None]
        if K is not None and K < s.nslot:
            r = torch.rand(t.shape, device=t.device, generator=gen); r[~ok] = -1; tk = r.topk(K, 1); t = t.gather(1, tk.indices); ok = tk.values >= 0
        return torch.where(ok, t, 2 + c[:, None]), ok   # padded tokens: the side's first own ply >= 2 (exists in every game: >= 40 moves); they are masked
    @torch.no_grad()
    def tokens(s, rows, t, sym=None):
        B, K = t.shape; WW = s.win * s.win; Rg = s.R[rows]; Cg = s.C[rows]; dd = s.D[rows]; r0 = Rg.gather(1, t); c0 = Cg.gather(1, t); tt = t.to(torch.int16)[:, :, None]
        alive = (s.j[None, None, :] < tt) & (dd[:, None, :] >= tt); inw = alive & ((Rg[:, None, :] - r0[:, :, None]).abs() <= s.hw) & ((Cg[:, None, :] - c0[:, :, None]).abs() <= s.hw); b_, k_, j_ = inw.nonzero(as_tuple=True)
        tk = t[b_, k_]; rec = tk - j_; val = torch.where(rec <= 4, 3 + rec, torch.where((rec & 1) == 0, 1, 2)).to(torch.uint8)   # the last four moves: codes 4..7; older stones: 1 = the mover's (same parity), 2 = the other side's
        cell = (Rg[b_, j_].long() - r0[b_, k_].long() + s.hw) * s.win + Cg[b_, j_].long() - c0[b_, k_].long() + s.hw; w = s.offb[s.M[rows].gather(1, t).long()].clone(); w.view(-1)[(b_ * K + k_) * WW + cell] = val
        w = w if sym is None else w.gather(2, s.perm[sym][:, None, :].expand(B, K, -1)); r0 = r0.long(); c0 = c0.long(); cheb = lambda q: torch.maximum((r0 - Rg.gather(1, q).long()).abs(), (c0 - Cg.gather(1, q).long()).abs()).clamp(max=9)
        return dict(win=w, d1=cheb(t - 1), d2=cheb(t - 2), line=torch.minimum(torch.minimum(r0, 18 - r0), torch.minimum(c0, 18 - c0)), cap=(dd[:, None, :] == tt).sum(-1).clamp(max=3), ply=t // 8)
class MidNet2(nn.Module):
    def __init__(s, NP, P=320, D=256, NL=4, win=9, hid=768, tokl=1, drop=0.1):
        super().__init__(); s.win = win; s.cell = nn.EmbeddingBag(NC * win * win, hid, mode='sum'); s.register_buffer('coff', NC * torch.arange(win * win), persistent=False)
        s.fe = nn.ModuleDict({'d1': nn.Embedding(10, hid), 'd2': nn.Embedding(10, hid), 'line': nn.Embedding(10, hid), 'cap': nn.Embedding(4, hid), 'ply': nn.Embedding(P // 8 + 1, hid)})
        layers = [nn.LayerNorm(hid), nn.GELU()] + sum([[nn.Linear(hid, hid), nn.GELU()] for _ in range(tokl - 1)], []) + [nn.Linear(hid, D)]; s.tok = nn.Sequential(*layers); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, drop, batch_first=True, norm_first=True), NL, enable_nested_tensor=False); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D)); s.W = nn.Parameter(torch.randn(NP, D) * .02)
        for e_ in [s.cell] + list(s.fe.values()): nn.init.normal_(e_.weight, std=.02)
    def emb(s, tk, valid, c):   # tk = Games.tokens(...), valid [B, K] bool, c [B] colour of the side
        B, K, C = tk['win'].shape; h = s.cell((tk['win'].long() + s.coff[None, None, :]).view(B * K, C)).view(B, K, -1)
        for f in s.fe: h = h + s.fe[f](tk[f])
        h = s.tok(h); h = s.enc(torch.cat([s.cls(c)[:, None], h], 1), src_key_padding_mask=torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=h.device), ~valid], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    def logits(s, e): return e @ nn.functional.normalize(s.W, dim=1).T.to(e.dtype)
@torch.no_grad()
def mid2_logp(model, gm, rows, c, scale=30., temp=1.0, bs=512, tta=1):   # log player posterior for the sides (rows, c): all own moves; cosines in fp32
    # tta = 1 (default): the boards as stored, no symmetry. tta = 2 / 4 / 8 (2026-11-16): the mean log posterior over the first tta board symmetries (0 = identity),
    # renormalised - training shows one random symmetry per side, so every symmetry is in-distribution (fold 0, alone: NLL -0.011 / -0.017 / -0.018, top-1 +0.2 points)
    model.eval(); out = []
    for b in range(0, len(rows), bs):
        r = rows[b:b + bs]; cc = c[b:b + bs]; t, ok = gm.slots(r, cc); kmax = max(int(ok.sum(1).max()), 1); t, ok = t[:, :kmax], ok[:, :kmax]   # valid own plies are a prefix of the slots
        tk = gm.tokens(r, t); lp = 0
        for s_ in range(tta):
            tks = tk if s_ == 0 else {**tk, 'win': tk['win'].gather(2, gm.perm[s_][None, None, :].expand(len(r), t.shape[1], -1))}
            with torch.autocast('cuda', dtype=torch.bfloat16): e = model.emb(tks, ok, cc)
            lp = lp + torch.log_softmax(scale * model.logits(e.float()) / temp, 1) / tta
        out.append(lp if tta == 1 else torch.log_softmax(lp, 1))
    return torch.cat(out)
if __name__ == '__main__': os.makedirs(ND, exist_ok=True); build(int(sys.argv[1]) if len(sys.argv) > 1 else 320)
