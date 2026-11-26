"""E29: shared parts of the player-identity networks (experiments/idnet3.py, experiments/idnet_feats.py).
Input of the network: the first L plies of a game (absolute coordinates), a marker on the moves of the side to identify and that side's colour.
Transformer encoder -> normalised embedding -> cosine classifier over the labelled training players.
Options (2026-11-15): cproto = separate class prototypes for Black and White sides (a player's openings as Black and as White are unrelated sequences, so one
prototype per player forces the encoder to memorise the link); sub = sub-centres per prototype (several repertoires per player; the logit is the largest cosine);
ctx = a mask vector that can hide the other side's moves (self-training on opponent sides without showing who they played: no memory of pairs of players);
aux = Go-specific inputs derived from the sequence (move offsets, line height, 3x3 shape)."""
import os, sys, math
import numpy as np, pandas as pd, torch, torch.nn as nn
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = f'{ROOT}/data_proc/exp/idnet'; K = 5
def player_folds(pl_np, NP, cv=f'{ROOT}/runs/cv_ABD2d0_v5/oof.npz'):   # the PLAYER folds of the stackers (all 8,007 players are in the D2 table)
    z = np.load(cv); pf = np.full(NP, -1); pf[z['player']] = z['fold']; assert (pf[np.unique(pl_np)] >= 0).all(), 'players without a stacker fold'; return pf
def load_games(L, dev='cuda'):
    g = np.load(f'{ROOT}/data_proc/v11/games.npz'); mv = np.load(f'{ROOT}/data_proc/v11/moves.npy', mmap_mode='r'); idx = np.flatnonzero((g['hd'] <= 1) & (g['n_moves'] >= L)); G = len(idx)
    SEQ = torch.tensor(np.asarray(mv)[(g['move_ptr'][idx][:, None] + np.arange(L)[None, :]).ravel()].reshape(G, L).astype(np.int64), device=dev)
    pl = torch.tensor(g['player'][idx].astype(np.int64), device=dev); col = torch.tensor(g['color'][idx].astype(np.int64), device=dev); lab = g['label'][idx].astype(int); NP = int(pl.max()) + 1
    plab = np.zeros(NP, int); plab[g['player'][idx]] = lab; fold = torch.tensor((idx.astype(np.int64) * 2654435761 % 1000003) % K, device=dev)   # game folds
    return dict(idx=idx, SEQ=SEQ, pl=pl, col=col, lab=lab, NP=NP, plab=plab, fold=fold, hd=g['hd'][idx].astype(int), onehot=torch.tensor(np.eye(10, dtype=np.float32)[plab], device=dev))
def test_rows(L, dev='cuda'):   # the OPPONENT side of every test game (questions are single-colour: color_1)
    sys.path.insert(0, f'{ROOT}/src'); from common import parse_moves
    rows = []; keys = []
    for f in ('public', 'private'):
        df = pd.read_csv(f'{ROOT}/tests/rank_prediction_test_{f}.csv')
        for _, q in df.iterrows():
            c = 0 if str(q['color_1']).strip().upper().startswith('B') else 1; assert all(str(q[f'color_{k}']).strip().upper()[:1] == str(q['color_1']).strip().upper()[:1] for k in range(1, int(q['num_games']) + 1)), 'a question with mixed colours (review 2026-11-15: every reader assumes single-colour questions)'
            for k in range(1, int(q['num_games']) + 1): rows.append((parse_moves(q[f'sgf_{k}']).astype(np.int64)[:L], 1 - c)); keys.append(f'{q["question_id"]}#{k}')
    return torch.tensor(np.stack([r_[0] for r_ in rows]), device=dev), torch.tensor(np.array([r_[1] for r_ in rows]), device=dev), np.array(keys)
class Net(nn.Module):
    def __init__(s, NP, L=40, D=256, NL=4, cproto=False, sub=1, drop=0.1, ctx=False, aux=0):
        super().__init__(); s.L, s.cproto, s.sub, s.aux = L, bool(cproto), int(sub), int(aux); s.mk = nn.Parameter(torch.zeros(D)) if ctx else None; s.ce = nn.Embedding(361, D); s.pe = nn.Embedding(L, D); s.oe = nn.Embedding(2, D); s.cls = nn.Embedding(2, D)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 8, 4 * D, drop, batch_first=True, norm_first=True), NL); s.out = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, D))
        s.W = nn.Parameter(torch.randn(NP, D) * .02) if not (s.cproto or s.sub > 1) else nn.Parameter(torch.randn((2 if s.cproto else 1) * s.sub, NP, D) * .02)   # 2-D = the layout of idnet.py / idnet2.py weights
        if s.aux:   # Go-specific inputs computed from the move sequence itself: offset to the previous move and to the mover's own previous move, line height, 3x3 shape around the move (no captures)
            s.r1 = nn.Embedding(37 * 37 + 1, D); s.r2 = nn.Embedding(37 * 37 + 1, D); s.ln = nn.Embedding(10, D); s.pt = nn.Embedding(4 ** 8, D)
            for e_ in (s.r1, s.r2, s.ln, s.pt): nn.init.normal_(e_.weight, std=.02)
            bi = [i * 21 + j for i in range(21) for j in range(21) if i in (0, 20) or j in (0, 20)]
            s.register_buffer('border', torch.tensor(bi), persistent=False); s.register_buffer('nb', torch.tensor([-22, -21, -20, -1, 1, 20, 21, 22]), persistent=False); s.register_buffer('p4', 4 ** torch.arange(8), persistent=False)
    def emb(s, x, c, hide=None):   # x [B, L] coordinates, c [B] colour of the side to identify (0 = Black: its moves are the even plies); hide [B] bool: the OTHER side's moves are replaced by a mask vector (needs ctx=True)
        ar = torch.arange(s.L, device=x.device); own = (ar[None, :] % 2) == c[:, None]; h = s.ce(x)
        if s.aux: r1, r2, ln, pt = s.aux_feats(x); h = h + s.r1(r1) + s.r2(r2) + s.ln(ln) + s.pt(pt)
        if hide is not None: h = torch.where((hide[:, None] & ~own)[:, :, None], s.mk.to(h.dtype)[None, None, :], h)
        h = h + s.pe(ar)[None] + s.oe(own.long()); h = s.enc(torch.cat([s.cls(c)[:, None], h], 1)); return nn.functional.normalize(s.out(h[:, 0]), dim=1)
    @torch.no_grad()
    def aux_feats(s, x):   # x [B, L] -> offsets (to the previous move, to the mover's previous move; 0 = none), line height 0..9, 3x3 shape code relative to the mover (0 empty, 1 own, 2 other, 3 edge)
        B, L = x.shape; xx, yy = x // 19, x % 19
        def rel(k): return torch.cat([x.new_zeros(B, k), (xx[:, k:] - xx[:, :-k] + 18) * 37 + (yy[:, k:] - yy[:, :-k] + 18) + 1], 1)
        ln = torch.minimum(torch.minimum(xx, 18 - xx), torch.minimum(yy, 18 - yy)); p = (xx + 1) * 21 + (yy + 1); board = x.new_zeros(B, 441); board[:, s.border] = 3; ar = torch.arange(B, device=x.device); codes = []
        for t in range(L):
            m = (t % 2) + 1; nb = board.gather(1, p[:, t, None] + s.nb[None, :]); rv = torch.where(nb == 0, 0, torch.where(nb == 3, 3, torch.where(nb == m, 1, 2))); codes.append((rv * s.p4[None, :]).sum(1)); board[ar, p[:, t]] = m
        return rel(1), rel(2), ln, torch.stack(codes, 1)
    def logits(s, e, c):   # cosines to the class prototypes of the side's colour
        if s.W.dim() == 2: return e @ nn.functional.normalize(s.W, dim=1).T.to(e.dtype)
        Wn = nn.functional.normalize(s.W, dim=2).to(e.dtype)
        if not s.cproto: return torch.stack([e @ Wn[k].T for k in range(s.sub)], 0).max(0).values
        zs = [torch.stack([e @ Wn[cc * s.sub + k].T for k in range(s.sub)], 0).max(0).values for cc in (0, 1)]; return torch.where((c == 0)[:, None], zs[0], zs[1])
@torch.no_grad()
def player_probs(models, x, c, excl=None, temp=1.0, scale=30., bs=4096, fmask=None):   # mean player posterior of the networks; excl = a player that cannot be the answer; fmask = (M [F, players] additive, f [B] row -> mask index)
    out = []
    for m in models: m.eval()
    for b in range(0, len(x), bs):
        P = 0
        for m in models:
            with torch.autocast('cuda', dtype=torch.bfloat16): z = m.logits(m.emb(x[b:b + bs], c[b:b + bs]), c[b:b + bs])
            z = scale * z.float() / temp
            if excl is not None: z.scatter_(1, excl[b:b + bs, None], -1e9)
            if fmask is not None: z = z + fmask[0][fmask[1][b:b + bs]]
            P = P + torch.softmax(z, 1) / len(models)
        out.append(P)
    return torch.cat(out)
@torch.no_grad()
def score_sides(models, x, c, onehot, excl=None, y=None, temp=1.0, scale=30., chunk=16384, fmask=None):
    """Scores sides in chunks. Returns dict: summ [n, 12], topi / topp [n, 5]; with y (true players): top1, top5, nll, conf (largest posterior) and hit (top-1 correct) per side."""
    S, TI, TP, hit, hit5, nll, conf = [], [], [], [], [], [], []
    for b in range(0, len(x), chunk):
        P = player_probs(models, x[b:b + chunk], c[b:b + chunk], None if excl is None else excl[b:b + chunk], temp, scale, fmask=None if fmask is None else (fmask[0], fmask[1][b:b + chunk])); tk = P.topk(5, 1); S.append(summarise(P, onehot)); TI.append(tk.indices.cpu().numpy()); TP.append(tk.values.cpu().numpy())
        if y is not None: yy = y[b:b + chunk]; hit.append((tk.indices[:, 0] == yy).cpu().numpy()); hit5.append((tk.indices == yy[:, None]).any(1).cpu().numpy()); nll.append(-torch.log(P.gather(1, yy[:, None]) + 1e-12)[:, 0].cpu().numpy()); conf.append(tk.values[:, 0].cpu().numpy())
        del P
    out = dict(summ=np.concatenate(S), topi=np.concatenate(TI).astype(np.int32), topp=np.concatenate(TP))
    if y is not None: out.update(hit=np.concatenate(hit), top1=float(np.concatenate(hit).mean()), top5=float(np.concatenate(hit5).mean()), nll=float(np.concatenate(nll).mean()), conf=np.concatenate(conf))
    return out
def summarise(P, onehot):   # [B, players] -> [B, 12]: class posterior of the identified player, largest player posterior, normalised entropy
    return torch.cat([P @ onehot, P.max(1, keepdim=True).values, (-(P * torch.log(P + 1e-12)).sum(1, keepdim=True)) / math.log(P.shape[1])], 1).cpu().numpy()
