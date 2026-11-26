"""Move-sequence Transformer on the per-move KataGo outputs (src/seq_data.py): one token per move (both sides), Transformer encoder,
[CLS | mean of the target player's tokens | mean of the opponent's tokens] -> 10 rank logits per game.
Fold-crossed over players with the stacker's folds (runs/cv_AB_v5/folds.csv), so the per-game outputs are out-of-fold and can be stacker
features; the fold models are averaged at test time (src/seq_predict.py). Inside each fold 10% of the training players are held out to pick
the epoch (EMA weights, lowest log-loss); the held-out fold itself is only reported.
  python src/seq_train.py --name seq1 --data data_proc/seq/AB.npz [--epochs 20 --d 192 --layers 4 --bs 128 --lr 5e-4] [--only-fold 0]
Writes runs/<name>/fold<f>.pt, oof.npz (key, logits, label, player, fold), history.csv, log.txt."""
import argparse, copy, json, math, os, sys, time
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NUM_CLASSES, score_metric
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


class SeqRank(nn.Module):
    def __init__(s, nf, ng, d=192, layers=4, heads=4, ff=768, drop=0.1, maxlen=400):
        super().__init__()
        s.inp = nn.Sequential(nn.Linear(nf, d), nn.GELU(), nn.Linear(d, d)); s.side = nn.Embedding(2, d); s.pos = nn.Embedding(maxlen, d)
        s.glob = nn.Sequential(nn.Linear(ng, d), nn.GELU(), nn.Linear(d, d)); s.cls = nn.Parameter(torch.zeros(1, 1, d)); s.maxlen = maxlen
        layer = nn.TransformerEncoderLayer(d, heads, ff, drop, activation='gelu', batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False); s.norm = nn.LayerNorm(d)
        s.head = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(drop), nn.Linear(d, NUM_CLASSES))

    def embed(s, x, mask, glob):
        """x [B, L, NF] (feature 0 = side), mask [B, L] True on real moves (token dropout only clears mask bits) -> pooled [B, 3d]."""
        B, L, _ = x.shape; side = x[..., 0].round().long().clamp(0, 1); pos = torch.arange(L, device=x.device).clamp(max=s.maxlen - 1)[None].expand(B, -1)
        h = s.inp(x) + s.side(side) + s.pos(pos); h = torch.cat([s.cls + s.glob(glob)[:, None], h], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), ~mask], 1); h = s.norm(s.enc(h, src_key_padding_mask=pad))
        t = (mask & (side == 1)).unsqueeze(-1).to(h.dtype); o = (mask & (side == 0)).unsqueeze(-1).to(h.dtype); hb = h[:, 1:]
        return torch.cat([h[:, 0], (hb * t).sum(1) / t.sum(1).clamp(min=1), (hb * o).sum(1) / o.sum(1).clamp(min=1)], 1)

    def forward(s, x, mask, glob):
        return s.head(s.embed(x, mask, glob))


def soft_targets(y, eps):
    """1 - eps on the label, eps shared by the adjacent ranks (the metric gives e^-1 for them)."""
    t = torch.zeros(len(y), NUM_CLASSES, device=y.device); t.scatter_(1, y[:, None], 1.0); n = torch.zeros_like(t)
    n.scatter_(1, (y - 1).clamp(min=0)[:, None], 1.0); n.scatter_add_(1, (y + 1).clamp(max=NUM_CLASSES - 1)[:, None], torch.ones(len(y), 1, device=y.device)); n = n * (1 - t)
    return (1 - eps) * t + eps * n / n.sum(1, keepdim=True).clamp(min=1)


class Data:
    def __init__(s, path, dev, cols=None):
        z = np.load(path, allow_pickle=False); s.tok = torch.from_numpy(z['tok']).to(dev); s.ptr = torch.from_numpy(z['ptr']).to(dev); s.glob = torch.from_numpy(z['glob']).to(dev)
        if cols is not None: s.tok = s.tok[:, torch.as_tensor(cols, device=dev)].contiguous()
        s.side_only = ''; s.key = z['key']; s.label = z['label'].astype(np.int64); s.player = z['player']; s.len = np.diff(z['ptr']); s.y = torch.from_numpy(s.label).to(dev); s.dev = dev; s.nf = s.tok.shape[1]; s.ng = z['glob'].shape[1]

    def batch(s, ids):
        ids = torch.as_tensor(ids, device=s.dev); st = s.ptr[ids]; ln = s.ptr[ids + 1] - st; ar = torch.arange(int(ln.max()), device=s.dev)[None]
        mask = ar < ln[:, None]; x = s.tok[(st[:, None] + ar).clamp(max=len(s.tok) - 1)].float() * mask.unsqueeze(-1)
        if s.side_only: mask = mask & ((x[..., 0] > 0.5) if s.side_only == 'target' else (x[..., 0] < 0.5))
        return x, mask, s.glob[ids], s.y[ids]


def batches(ids, lens, bs, rng, shuffle=True):
    """Length-bucketed batches: shuffle, sort chunks of 20 batches by length, shuffle the batch order."""
    ids = np.array(ids)
    if not shuffle: ids = ids[np.argsort(lens[ids], kind='stable')]; return [ids[i:i + bs] for i in range(0, len(ids), bs)]
    rng.shuffle(ids); out = []
    for i in range(0, len(ids), bs * 20):
        c = ids[i:i + bs * 20]; c = c[np.argsort(lens[c], kind='stable')]; out += [c[j:j + bs] for j in range(0, len(c), bs)]
    rng.shuffle(out); return out


def bag_batches(ids, player, bs, K, rng):
    """MIL batches: every player's games (shuffled) are cut into bags of 1..K games; a batch is a list of bags with about bs games."""
    by = {}
    for g in rng.permutation(ids): by.setdefault(int(player[g]), []).append(int(g))
    bags = []
    for gs in by.values():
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
def predict(model, D, ids, bs=512):
    model.eval(); out = np.zeros((len(ids), NUM_CLASSES), np.float32); pos = {int(g): i for i, g in enumerate(ids)}
    for b in batches(ids, D.len, bs, None, shuffle=False):
        x, mask, glob, _ = D.batch(b)
        with torch.autocast('cuda', dtype=torch.bfloat16): l = model(x, mask, glob)
        out[[pos[int(g)] for g in b]] = l.float().cpu().numpy()
    return out


def metrics(logits, y, player):
    lp = logits - logits.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True)); acc = float((logits.argmax(1) == y).mean()); ll = float(-lp[np.arange(len(y)), y].mean())
    d = pd.DataFrame(lp); d['p'] = player; g = d.groupby('p'); m = g.mean().values; n = g.size().values; py = pd.Series(y).groupby(player).first().values; ok = n >= 3
    return dict(acc=acc, logloss=ll, score=float(score_metric(logits.argmax(1), y)), pooled=float(score_metric(m[ok].argmax(1), py[ok])) if ok.any() else float('nan'))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--data', required=True); ap.add_argument('--folds', default=os.path.join(ROOT, 'runs', 'cv_AB_v5', 'folds.csv'))
    ap.add_argument('--epochs', type=int, default=20); ap.add_argument('--bs', type=int, default=128); ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--d', type=int, default=192); ap.add_argument('--layers', type=int, default=4); ap.add_argument('--heads', type=int, default=4); ap.add_argument('--ff', type=int, default=768); ap.add_argument('--drop', type=float, default=0.1)
    ap.add_argument('--tok-drop', type=float, default=0.2, help='each batch drops a random fraction (uniform in [0, this]) of the moves'); ap.add_argument('--eps', type=float, default=0.1); ap.add_argument('--ema', type=float, default=0.999)
    ap.add_argument('--inner', type=float, default=0.1, help='fraction of the training players held out to pick the epoch'); ap.add_argument('--only-fold', type=int, default=-1); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bag', type=int, default=1, help='MIL: bags of 1..K games of one player; loss = CE on the bag-mean logits + --pos-w x per-game CE (1 = per-game CE only)'); ap.add_argument('--pos-w', type=float, default=0.5)
    ap.add_argument('--side-only', default='', choices=['', 'opp', 'target'], help='feed only that side\'s moves to the model (the other side\'s tokens are masked out everywhere): a clean one-side evidence channel')
    ap.add_argument('--game-frac', type=float, default=1.0, help='learning curve: keep this fraction of every training player\'s games (at least one)')
    ap.add_argument('--preset', default='all', help='token features: all | main (main net only: 12 columns) | mainN with N profiles spread over the 11, e.g. main3')
    a = ap.parse_args(); dev = torch.device('cuda'); torch.manual_seed(a.seed); cols = None
    if a.preset != 'all':
        k = int(a.preset[4:] or 0); prof = [] if k == 0 else sorted(set(np.round(np.linspace(0, 10, k)).astype(int).tolist())); cols = list(range(12)) + [12 + 11 * b + j for b in range(4) for j in prof]
    if os.environ.get('GPU_FRAC'): torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_FRAC']))
    run = os.path.join(ROOT, 'runs', a.name); os.makedirs(run, exist_ok=True); logf = open(os.path.join(run, 'log.txt'), 'a')
    def P(*s):
        m = ' '.join(str(x) for x in s); print(m, flush=True); logf.write(m + '\n'); logf.flush()
    D = Data(a.data, dev, cols); D.side_only = a.side_only; fo = pd.read_csv(a.folds).set_index('player')['fold']; fold = fo.reindex(D.player).values; assert not np.isnan(fold).any(), 'players without a fold'; fold = fold.astype(int)
    P(json.dumps(vars(a))); P(f'{len(D.key)} games, {len(D.tok)} tokens x {D.nf}, folds {np.bincount(fold).tolist()}')
    oof = np.zeros((len(D.key), NUM_CLASSES), np.float32); done = np.zeros(len(D.key), bool); H = []; hp = os.path.join(run, 'history.csv')
    for f in range(int(fold.max()) + 1):
        if a.only_fold >= 0 and f != a.only_fold: continue
        rng = np.random.default_rng(1000 * a.seed + f); te = np.flatnonzero(fold == f); trp = np.unique(D.player[fold != f]); inner = rng.choice(trp, int(a.inner * len(trp)), replace=False)
        isin = np.isin(D.player, inner); tr = np.flatnonzero((fold != f) & ~isin); va = np.flatnonzero((fold != f) & isin)
        if a.game_frac < 1:
            o = rng.permutation(tr); pl_ = pd.Series(D.player[o]); rk = pl_.groupby(pl_).cumcount().values; nn_ = pl_.map(pl_.value_counts()).values; tr = np.sort(o[rk < np.maximum(1, np.round(a.game_frac * nn_))])
        model = SeqRank(D.nf, D.ng, a.d, a.layers, a.heads, a.ff, a.drop).to(dev); ema = copy.deepcopy(model).requires_grad_(False)
        decay = [p for n, p in model.named_parameters() if p.ndim >= 2]; plain = [p for n, p in model.named_parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([{'params': decay, 'weight_decay': a.wd}, {'params': plain, 'weight_decay': 0.0}], lr=a.lr, betas=(0.9, 0.98)); nb = math.ceil(len(tr) / a.bs); total = a.epochs * nb; warm = max(1, total // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: (i + 1) / warm if i < warm else 0.5 * (1 + math.cos(math.pi * (i - warm) / max(1, total - warm))))
        if f == 0 or a.only_fold >= 0: P(f'model {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters; fold {f}: train {len(tr)} inner {len(va)} held-out {len(te)} games, {nb} steps/epoch')
        best = (1e9, None, 0); t0 = time.time(); step = 0
        for ep in range(a.epochs):
            model.train(); tl = 0.0; tn = 0; te0 = time.time()
            for b in (batches(tr, D.len, a.bs, rng) if a.bag <= 1 else bag_batches(tr, D.player, a.bs, a.bag, rng)):
                bags = None
                if a.bag > 1: bags = b; b = np.concatenate([np.asarray(g) for g in bags])
                x, mask, glob, y = D.batch(b)
                if a.tok_drop > 0: mask = mask & (torch.rand(mask.shape, device=dev) > a.tok_drop * float(rng.random()))
                with torch.autocast('cuda', dtype=torch.bfloat16): logits = model(x, mask, glob)
                logits = logits.float(); loss = -(soft_targets(y, a.eps) * F.log_softmax(logits, 1)).sum(1).mean()
                if bags is not None:
                    cnt = torch.tensor([len(g) for g in bags], device=dev); bid = torch.repeat_interleave(torch.arange(len(bags), device=dev), cnt); first = torch.cumsum(cnt, 0) - cnt
                    bl = torch.zeros(len(bags), NUM_CLASSES, device=dev).index_add_(0, bid, logits) / cnt[:, None]
                    loss = -(soft_targets(y[first], a.eps) * F.log_softmax(bl, 1)).sum(1).mean() + a.pos_w * loss
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
                with torch.no_grad():
                    dk = min(a.ema, (1 + step) / (10 + step))
                    for pe, pm in zip(ema.parameters(), model.parameters()): pe.mul_(dk).add_(pm.detach(), alpha=1 - dk)
                tl += float(loss.detach()) * len(b); tn += len(b)
            mv = metrics(predict(ema, D, va), D.label[va], D.player[va]); mt = metrics(predict(ema, D, te), D.label[te], D.player[te])
            if mv['logloss'] < best[0]: best = (mv['logloss'], copy.deepcopy(ema.state_dict()), ep + 1)
            H.append(dict(fold=f, epoch=ep + 1, train_loss=tl / tn, inner_acc=mv['acc'], inner_logloss=mv['logloss'], inner_pooled=mv['pooled'], val_acc=mt['acc'], val_logloss=mt['logloss'], val_score_argmax=mt['pooled'], minutes=(time.time() - t0) / 60, lr=sched.get_last_lr()[0])); pd.DataFrame(H).to_csv(hp, index=False)
            P(f'fold {f} ep{ep + 1} step {nb}/{nb} loss {tl / tn:.4f} inner acc {mv["acc"]:.4f} logloss {mv["logloss"]:.4f} | held-out acc {mt["acc"]:.4f} logloss {mt["logloss"]:.4f} pooled {mt["pooled"]:.4f} | {len(tr) / (time.time() - te0):.0f} games/s')
        ema.load_state_dict(best[1]); oof[te] = predict(ema, D, te); done[te] = True; m = metrics(oof[te], D.label[te], D.player[te])
        torch.save({'model': best[1], 'args': vars(a), 'nf': D.nf, 'ng': D.ng, 'epoch': best[2], 'fold': f}, os.path.join(run, f'fold{f}.pt'))
        P(f'fold {f} done: epoch {best[2]} picked (inner logloss {best[0]:.4f}); held-out acc {m["acc"]:.4f} logloss {m["logloss"]:.4f} score {m["score"]:.4f} pooled {m["pooled"]:.4f}; {(time.time() - t0) / 60:.1f} min')
        np.savez(os.path.join(run, 'oof.npz'), key=D.key, logits=oof, label=D.label, player=D.player, fold=fold, done=done)
    if done.any():
        m = metrics(oof[done], D.label[done], D.player[done]); P(f'OOF over {int(done.sum())} games: single-game acc {m["acc"]:.4f} logloss {m["logloss"]:.4f} score {m["score"]:.4f}; player-pooled {m["pooled"]:.4f}')
    P('done.')


if __name__ == '__main__':
    main()
