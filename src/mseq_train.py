"""Game-sequence Transformer on raw moves (src/mseq_data.py tokens, no engine): every move of a game is a token (point, 3x3 pattern, 20
board-replay features, move index), Transformer encoder, [CLS | mean of the target's tokens | mean of the opponent's] -> 10 rank logits.
Trained on ALL games of the training players (bags of 1..K games of one player: CE on the bag-mean logits + pos-w x per-game CE, adjacent
soft targets, random board symmetry on the point embedding), evaluated on the validation players of data_proc/split.npz with test-like
questions (5/10/15/20 games of one colour): micro over players as sampled and macro over classes (a class-balanced test).
  python src/mseq_train.py --name mseq1 [--epochs 12 --d 192 --layers 4 --bs 256 --bag 4] [--fold F: hold out stacker fold F instead of the val players]
Writes runs/<name>/{log.txt, history.csv, best.pt, val_logits.npz}."""
import argparse, copy, json, math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NUM_CLASSES, score_metric, decide
from mseq_data import CARD, _canon_table
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); PROC = os.environ.get('AICUP_PROC', os.path.join(ROOT, 'data_proc', 'v11'))


def sym_table():
    P = np.zeros((8, 362), np.int64); r, c = np.divmod(np.arange(361), 19)
    for t in range(8):
        rr, cc = (18 - r if t & 1 else r), (18 - c if t & 2 else c)
        if t & 4: rr, cc = cc, rr
        P[t, :361] = rr * 19 + cc; P[t, 361] = 361
    return P


class MSeq(nn.Module):
    def __init__(s, npat, d=192, layers=4, heads=4, ff=768, drop=0.1, maxlen=400, pool='all'):
        super().__init__(); s.pool = pool  # all: [CLS | target mean | opponent mean]; opp / target: only that side's mean (an evidence channel of its own)
        s.register_buffer('off', torch.tensor(np.concatenate([[0], np.cumsum(CARD)[:-1]]), dtype=torch.long)); s.feat = nn.EmbeddingBag(int(sum(CARD)), d, mode='sum')
        s.pt = nn.Embedding(362, d); s.pat = nn.Embedding(npat + 1, d); s.pos = nn.Embedding(maxlen, d); s.glob = nn.Embedding(20, d); s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.maxlen = maxlen; s.inorm = nn.LayerNorm(d)
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation='gelu', batch_first=True, norm_first=True); s.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); s.norm = nn.LayerNorm(d)
        s.head = nn.Sequential(nn.Linear((3 if pool == 'all' else 1) * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, NUM_CLASSES))

    def forward(s, f, pt, pat, mask, glob):
        """f [B, L, NF] long, pt [B, L] long (361 = padding), pat [B, L] long, mask [B, L] bool, glob [B] long (colour * 10 + handicap)."""
        B, L, nf = f.shape; h = s.feat((f + s.off).reshape(B * L, nf)).reshape(B, L, -1) + s.pt(pt) + s.pat(pat) + s.pos(torch.arange(L, device=f.device).clamp(max=s.maxlen - 1))[None]
        h = torch.cat([s.cls + s.glob(glob)[:, None], s.inorm(h)], 1); pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=f.device), ~mask], 1); h = s.norm(s.enc(h, src_key_padding_mask=pad)); hb = h[:, 1:]
        t = (mask & (f[..., 0] == 1)).unsqueeze(-1).to(h.dtype); o = (mask & (f[..., 0] == 0)).unsqueeze(-1).to(h.dtype)
        mt = (hb * t).sum(1) / t.sum(1).clamp(min=1); mo = (hb * o).sum(1) / o.sum(1).clamp(min=1)
        return s.head(torch.cat([h[:, 0], mt, mo], 1) if s.pool == 'all' else (mo if s.pool == 'opp' else mt))


def soft_targets(y, eps):
    t = torch.zeros(len(y), NUM_CLASSES, device=y.device); t.scatter_(1, y[:, None], 1.0); n = torch.zeros_like(t)
    n.scatter_(1, (y - 1).clamp(min=0)[:, None], 1.0); n.scatter_add_(1, (y + 1).clamp(max=NUM_CLASSES - 1)[:, None], torch.ones(len(y), 1, device=y.device)); n = n * (1 - t)
    return (1 - eps) * t + eps * n / n.sum(1, keepdim=True).clamp(min=1)


class Data:
    def __init__(s, root, dev):
        g = np.load(os.path.join(PROC, 'games.npz')); s.ptr_np = g['move_ptr'].astype(np.int64); s.label = g['label'].astype(np.int64); s.player = g['player']; s.color = g['color'].astype(np.int64); hd = g['hd'].astype(np.int64) if 'hd' in g else np.zeros(len(s.label), np.int64)
        T = int(s.ptr_np[-1]); canon = _canon_table(); u = np.unique(canon); lut = np.zeros(65536, np.int16); lut[u] = np.arange(len(u)); s.npat = len(u)
        s.F = torch.from_numpy(np.load(os.path.join(root, 'F.npy'), mmap_mode='r')[:T].copy()).to(dev); s.pt = torch.from_numpy(np.load(os.path.join(root, 'pt.npy'))[:T]).to(dev)
        s.pat = torch.from_numpy(lut[np.load(os.path.join(root, 'pat.npy'))[:T]]).to(dev); s.ptr = torch.from_numpy(s.ptr_np).to(dev); s.y = torch.from_numpy(s.label).to(dev); s.glob = torch.from_numpy(s.color * 10 + np.minimum(hd, 9)).to(dev)
        s.len = np.diff(s.ptr_np); s.dev = dev; s.sym = torch.from_numpy(sym_table()).to(dev)

    def batch(s, ids, aug=False, maxlen=400):
        ids = torch.as_tensor(ids, device=s.dev); st = s.ptr[ids]; ln = (s.ptr[ids + 1] - st).clamp(max=maxlen); ar = torch.arange(int(ln.max()), device=s.dev)[None]; mask = ar < ln[:, None]; ix = (st[:, None] + ar).clamp(max=len(s.pt) - 1)
        f = s.F[ix].long() * mask.unsqueeze(-1); pt = torch.where(mask, s.pt[ix].long(), torch.full_like(ix, 361)); pat = torch.where(mask, s.pat[ix].long() + 1, torch.zeros_like(ix))
        if aug: pt = s.sym[torch.randint(0, 8, (len(ids),), device=s.dev)].gather(1, pt)
        return f, pt, pat, mask, s.glob[ids], s.y[ids]


def bag_batches(ids, player, bs, K, rng):
    order = rng.permutation(ids); pl = player[order]; o2 = np.argsort(pl, kind='stable'); order = order[o2]; pl = pl[o2]; cut = np.flatnonzero(np.diff(pl)) + 1; groups = np.split(order, cut); bags = []
    for gs in groups:
        i = 0
        while i < len(gs):
            k = int(rng.integers(1, K + 1)); bags.append(gs[i:i + k]); i += k
    out = []; cur = []; n = 0
    for j in rng.permutation(len(bags)):
        cur.append(bags[j]); n += len(bags[j])
        if n >= bs: out.append(cur); cur = []; n = 0
    if cur: out.append(cur)
    return out


@torch.no_grad()
def predict(model, D, ids, bs=768):
    model.eval(); out = np.zeros((len(ids), NUM_CLASSES), np.float32); order = np.argsort(D.len[ids], kind='stable')
    for i in range(0, len(ids), bs):
        j = order[i:i + bs]; f, pt, pat, mask, glob, _ = D.batch(ids[j])
        with torch.autocast('cuda', dtype=torch.bfloat16): out[j] = model(f, pt, pat, mask, glob).float().cpu().numpy()
    return out


def make_questions(D, ids, seed=0, per=2):
    """Test-like questions from held-out players: n in 5/10/15/20 games of one colour, `per` questions per (player, colour, size) that has enough games. Rows index into ids."""
    rng = np.random.default_rng(seed); d = pd.DataFrame({'i': np.arange(len(ids)), 'p': D.player[ids], 'c': D.color[ids]}); Q = []
    for (p, c), g in d.groupby(['p', 'c']):
        ii = g['i'].values
        for n in (5, 10, 15, 20):
            if len(ii) >= n:
                for _ in range(per): Q.append((p, n, rng.choice(ii, n, replace=False)))
    return Q


def question_scores(logits, y, Q):
    lp = logits - logits.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True)); qy = np.array([y[q[2][0]] for q in Q]); qn = np.array([q[1] for q in Q])
    Z = np.stack([lp[q[2]].mean(0) for q in Q]); pred = Z.argmax(1); P = np.exp(Z - Z.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); pd_ = decide(P); s = np.where(pred == qy, 1.0, np.where(np.abs(pred - qy) == 1, np.exp(-1), 0.0)); s2 = np.where(pd_ == qy, 1.0, np.where(np.abs(pd_ - qy) == 1, np.exp(-1), 0.0))
    mac = lambda v, yy: float(np.mean([v[yy == c].mean() for c in range(NUM_CLASSES) if (yy == c).any()]))
    return dict(micro=float(s.mean()), macro=mac(s, qy), macro_decide=mac(s2, qy), by_n={int(n): mac(s[qn == n], qy[qn == n]) for n in (5, 10, 15, 20)}, n=len(Q))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--data', default=os.path.join(ROOT, 'data_proc', 'mseq')); ap.add_argument('--epochs', type=int, default=12); ap.add_argument('--bs', type=int, default=256)
    ap.add_argument('--lr', type=float, default=6e-4); ap.add_argument('--wd', type=float, default=0.05); ap.add_argument('--d', type=int, default=192); ap.add_argument('--layers', type=int, default=4); ap.add_argument('--heads', type=int, default=4); ap.add_argument('--ff', type=int, default=768)
    ap.add_argument('--drop', type=float, default=0.1); ap.add_argument('--tok-drop', type=float, default=0.1); ap.add_argument('--eps', type=float, default=0.1); ap.add_argument('--ema', type=float, default=0.999); ap.add_argument('--bag', type=int, default=4); ap.add_argument('--pos-w', type=float, default=0.3)
    ap.add_argument('--fold', type=int, default=-1, help='hold out this stacker fold (runs/cv_AB_v5/folds.csv) instead of the validation players'); ap.add_argument('--limit', type=int, default=0, help='train on this many games only (smoke test)'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pool', default='all', choices=['all', 'opp', 'target'], help='which tokens feed the head: both sides with CLS, or one side only (evidence channel)')
    ap.add_argument('--eval-games', type=int, default=60, help='at most this many games per held-out player and colour are scored each epoch')
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    if os.environ.get('GPU_FRAC'): torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_FRAC']))
    run = os.path.join(ROOT, 'runs', a.name); os.makedirs(run, exist_ok=True); logf = open(os.path.join(run, 'log.txt'), 'a')
    def P(*s):
        m = ' '.join(str(x) for x in s); print(m, flush=True); logf.write(m + '\n'); logf.flush()
    t0 = time.time(); D = Data(a.data, dev); N = len(D.label)
    if a.fold >= 0:
        fo = pd.read_csv(os.path.join(ROOT, 'runs', 'cv_AB_v5', 'folds.csv')).set_index('player')['fold']; held = fo.reindex(D.player).values == a.fold
    else: held = np.isin(D.player, np.load(os.path.join(PROC, 'split.npz'))['val_players'])
    tr = np.flatnonzero(~held & (D.len >= 20)); va_all = np.flatnonzero(held & (D.len >= 20))
    if a.limit: tr = rng.choice(tr, a.limit, replace=False)
    d = pd.DataFrame({'i': va_all, 'p': D.player[va_all], 'c': D.color[va_all]}); va = d.groupby(['p', 'c'], group_keys=False).apply(lambda g: g.sample(min(len(g), a.eval_games), random_state=0))['i'].values; Q = make_questions(D, va)
    model = MSeq(D.npat, a.d, a.layers, a.heads, a.ff, a.drop, pool=a.pool).to(dev); ema = copy.deepcopy(model).requires_grad_(False)
    P(json.dumps(vars(a))); P(f'{N} games loaded in {time.time() - t0:.0f}s; train {len(tr)} games of {len(np.unique(D.player[tr]))} players, held out {len(va)} of {len(va_all)} games of {len(np.unique(D.player[va]))} players, {len(Q)} test-like questions; model {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters, {D.npat} patterns')
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and p.requires_grad]; plain = [p for n, p in model.named_parameters() if p.ndim < 2 and p.requires_grad]
    opt = torch.optim.AdamW([{'params': decay, 'weight_decay': a.wd}, {'params': plain, 'weight_decay': 0.0}], lr=a.lr, betas=(0.9, 0.98)); nb = math.ceil(len(tr) / a.bs); total = a.epochs * nb; warm = max(1, min(2000, total // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, total - warm)))); H = []; best = -1; step = 0
    for ep in range(a.epochs):
        model.train(); tl = 0.0; tn = 0; te0 = time.time(); B = bag_batches(tr, D.player, a.bs, a.bag, rng)
        for bi, bags in enumerate(B):
            b = np.concatenate(bags); f, pt, pat, mask, glob, y = D.batch(b, aug=True)
            if a.tok_drop > 0: mask = mask & (torch.rand(mask.shape, device=dev) > a.tok_drop * float(rng.random()))
            with torch.autocast('cuda', dtype=torch.bfloat16): logits = model(f, pt, pat, mask, glob)
            logits = logits.float(); cnt = torch.tensor([len(g) for g in bags], device=dev); bid = torch.repeat_interleave(torch.arange(len(bags), device=dev), cnt); first = torch.cumsum(cnt, 0) - cnt
            bl = torch.zeros(len(bags), NUM_CLASSES, device=dev).index_add_(0, bid, logits) / cnt[:, None]
            loss = -(soft_targets(y[first], a.eps) * F.log_softmax(bl, 1)).sum(1).mean() + a.pos_w * -(soft_targets(y, a.eps) * F.log_softmax(logits, 1)).sum(1).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            with torch.no_grad():
                dk = min(a.ema, (1 + step) / (10 + step))
                for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(dk).add_(pm.detach(), alpha=1 - dk)
            tl += float(loss.detach()) * len(b); tn += len(b)
            if (bi + 1) % 500 == 0: P(f'  ep{ep + 1} step {bi + 1}/{len(B)} loss {tl / tn:.4f} lr {sched.get_last_lr()[0]:.2e} {tn / (time.time() - te0):.0f} games/s')
        L = predict(ema, D, va); yv = D.label[va]; acc = float((L.argmax(1) == yv).mean()); lp = L - L.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True)); ll = float(-lp[np.arange(len(yv)), yv].mean()); qs = question_scores(L, yv, Q)
        H.append(dict(epoch=ep + 1, train_loss=tl / tn, val_acc=acc, val_logloss=ll, val_score_argmax=qs['macro'], q_micro=qs['micro'], q_macro=qs['macro'], q_macro_decide=qs['macro_decide'], **{f'q_n{n}': v for n, v in qs['by_n'].items()}, minutes=(time.time() - t0) / 60, lr=sched.get_last_lr()[0])); pd.DataFrame(H).to_csv(os.path.join(run, 'history.csv'), index=False)
        P(f'ep{ep + 1} step {len(B)}/{len(B)} loss {tl / tn:.4f} | held-out single game acc {acc:.4f} logloss {ll:.4f} | questions micro {qs["micro"]:.4f} macro {qs["macro"]:.4f} (decide {qs["macro_decide"]:.4f}) by size ' + ' '.join(f'n{n} {v:.3f}' for n, v in qs['by_n'].items()) + f' | {len(tr) / (time.time() - te0):.0f} games/s, {(time.time() - t0) / 60:.1f} min')
        if qs['macro'] > best:
            best = qs['macro']; torch.save({'model': ema.state_dict(), 'args': vars(a), 'npat': D.npat, 'epoch': ep + 1, 'val': qs}, os.path.join(run, 'best.pt')); np.savez(os.path.join(run, 'val_logits.npz'), key=va, logits=L, label=yv, player=D.player[va])
        torch.save({'model': model.state_dict(), 'ema': ema.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': ep + 1, 'args': vars(a), 'npat': D.npat}, os.path.join(run, 'last.pt'))
    P(f'done. best question macro {best:.4f}')


if __name__ == '__main__':
    main()
