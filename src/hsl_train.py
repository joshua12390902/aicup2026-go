"""Fine-tune KataGo's human-SL network (trunk 18x384, 26.9M params) for rank prediction on data_proc/hsl shards (experiments/hsl_build.py).
Head on the trunk: [mean-pool 384 | trunk at the played move 384 | log p(played move) under the rank-unknown meta] -> MLP -> 10 rank logits + strength beta.
Losses as src/train.py: bag CE on the mean logits of each game's positions (adjacent label smoothing), per-position CE, Bradley-Terry chained softmax on beta.
  AICUP_PROC=... python src/hsl_train.py --name hsl1 --epochs 3 --steps 4000 --bags 12 --moves 16 --lr 2e-5 --head-lr 1e-3
Checkpoints: runs/<name>/best.pt, last.pt (full model + head state dicts, beta_ref); eval = single-game accuracy on the val shards and
the query score over val players (all games of a player pooled, players with >= 2 games)."""
import argparse, glob, json, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import NUM_CLASSES, score_metric, decide
from hsl import build, meta_row
from hsl_data import unpack, features
from train import soft_targets, bt_loss
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')


class Shards:
    def __init__(self, files):
        self.bin, self.glob, self.act, self.label, self.player, self.game, self.gptr = [], [], [], [], [], [], [0]
        for f in files:
            z = np.load(f); self.bin.append(z['bin']); self.glob.append(z['glob']); self.act.append(z['act']); self.label.append(z['label']); self.player.append(z['player']); self.game.append(z['game'])
            self.gptr.extend((z['gptr'][1:] + self.gptr[-1]).tolist())
        self.bin = np.concatenate(self.bin); self.glob = np.concatenate(self.glob); self.act = np.concatenate(self.act).astype(np.int64)
        self.label = np.concatenate(self.label).astype(np.int64); self.player = np.concatenate(self.player); self.game = np.concatenate(self.game); self.gptr = np.asarray(self.gptr, np.int64)
        self.by_label = [np.flatnonzero(self.label == k) for k in range(NUM_CLASSES)]

    def positions(self, g): return np.arange(self.gptr[g], self.gptr[g + 1])


def symmetric(planes, act, s, feat):
    """planes [n,22,19,19], act [n]; KataGo symmetry s in 0..7 (>=4 transpose, &2 flip x, &1 flip y), same convention as Features.sym_tensor_pos."""
    if s >= 4: planes = planes.transpose(0, 1, 3, 2)
    if s & 2: planes = planes[:, :, :, ::-1]
    if s & 1: planes = planes[:, :, ::-1, :]
    return np.ascontiguousarray(planes), np.asarray([feat.sym_tensor_pos(int(p), s) for p in act], np.int64)


class Head(nn.Module):
    def __init__(self, ch=384):
        super().__init__(); self.norm = nn.LayerNorm(2 * ch + 1); self.fc = nn.Sequential(nn.Linear(2 * ch + 1, 256), nn.SiLU(), nn.Dropout(0.1), nn.Linear(256, NUM_CLASSES)); self.beta = nn.Sequential(nn.Linear(2 * ch + 1, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, trunk, act, logp):
        B = trunk.shape[0]; at = trunk.flatten(2)[torch.arange(B, device=trunk.device), :, act]
        f = self.norm(torch.cat([trunk.mean((2, 3)), at, logp[:, None]], 1)); return self.fc(f), self.beta(f).squeeze(1)


def _keep(m, i, o): m.captured = o  # forward hook on the last trunk block; a plain function, so deep copies (EMA) keep their own capture


class HSLRank(nn.Module):
    def __init__(self, device):
        super().__init__(); self.net, self.cfg = build(device); self.head = Head(self.cfg['trunk_num_channels']).to(device)
        self.net.blocks[-1].register_forward_hook(_keep); self.register_buffer('meta', torch.from_numpy(meta_row(None)).to(device))

    def forward(self, x, g, act):
        out = self.net(x, g, input_meta=self.meta.expand(len(x), -1)); pol = out[0][0][:, 0, :].float()
        logp = torch.log_softmax(pol, 1)[torch.arange(len(x), device=x.device), act]
        return self.head(self.net.blocks[-1].captured.float(), act, logp)


def batch(sh, rng, bags, moves, feat, augment=True):
    X, G, A, y, ptr = [], [], [], [], [0]
    for _ in range(bags):
        k = int(rng.integers(NUM_CLASSES)); g = int(rng.choice(sh.by_label[k])); pos = sh.positions(g); sel = np.sort(rng.choice(pos, min(moves, len(pos)), replace=False))
        p = unpack(sh.bin[sel]); a = sh.act[sel]
        if augment: p, a = symmetric(p, a, int(rng.integers(8)), feat)
        X.append(p); G.append(sh.glob[sel]); A.append(a); y.append(k); ptr.append(ptr[-1] + len(sel))
    return np.concatenate(X), np.concatenate(G), np.concatenate(A), np.asarray(y), np.asarray(ptr)


@torch.no_grad()
def evaluate(model, sh, dev, bs=256):
    model.eval(); L = np.zeros((len(sh.act), NUM_CLASSES), np.float32); Bt = np.zeros(len(sh.act), np.float32)
    for i in range(0, len(sh.act), bs):
        x = torch.from_numpy(unpack(sh.bin[i:i + bs])).to(dev); g = torch.from_numpy(sh.glob[i:i + bs]).to(dev); a = torch.from_numpy(sh.act[i:i + bs]).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16): l, b = model(x, g, a)
        L[i:i + bs] = l.float().cpu().numpy(); Bt[i:i + bs] = b.float().cpu().numpy()
    gl = np.stack([L[sh.gptr[g]:sh.gptr[g + 1]].mean(0) for g in range(len(sh.label))]); gb = np.asarray([Bt[sh.gptr[g]:sh.gptr[g + 1]].mean() for g in range(len(sh.label))])
    acc = float((gl.argmax(1) == sh.label).mean()); p = np.exp(gl - gl.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); ll = float(-np.log(p[np.arange(len(sh.label)), sh.label] + 1e-9).mean())
    Q, qy = [], []
    for pl in np.unique(sh.player):
        m = sh.player == pl
        if m.sum() >= 2: q = gl[m].mean(0); Q.append(q); qy.append(sh.label[m][0])
    if not Q: Q, qy = list(gl), list(sh.label)  # no player with several games (smoke data): one game per query
    Q = np.stack(Q); qy = np.asarray(qy); pq = np.exp(Q - Q.max(1, keepdims=True)); pq /= pq.sum(1, keepdims=True)
    ref = np.asarray([gb[sh.label == k].mean() for k in range(NUM_CLASSES)]); pb = np.argmin(np.abs(gb[:, None] - ref[None]), 1)
    model.train(); return {'val_game_acc': acc, 'val_game_logloss': ll, 'val_q_score_argmax': score_metric(pq.argmax(1), qy), 'val_q_score_decide': score_metric(decide(pq), qy), 'val_q_n': int(len(qy)), 'val_beta_game_acc': float((pb == sh.label).mean()), 'beta_span': float(ref[-1] - ref[0])}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--name', required=True); ap.add_argument('--data', default=os.path.join(ROOT, 'data_proc', 'hsl')); ap.add_argument('--epochs', type=int, default=3); ap.add_argument('--steps', type=int, default=4000)
    ap.add_argument('--bags', type=int, default=12); ap.add_argument('--moves', type=int, default=16); ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--head-lr', type=float, default=1e-3); ap.add_argument('--wd', type=float, default=1e-4)
    ap.add_argument('--pos-w', type=float, default=0.3); ap.add_argument('--bt-w', type=float, default=1.0); ap.add_argument('--eps', type=float, default=0.1); ap.add_argument('--ema', type=float, default=0.999); ap.add_argument('--freeze-blocks', type=int, default=0, help='freeze the embedding and the first N trunk blocks')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--resume', default=''); ap.add_argument('--eval-games', type=int, default=0, help='0 = all val games'); a = ap.parse_args()
    run = os.path.join(ROOT, 'runs', a.name); os.makedirs(run, exist_ok=True); json.dump(vars(a), open(os.path.join(run, 'args.json'), 'w'), indent=1); log = open(os.path.join(run, 'log.txt'), 'a')
    def P(*s):
        msg = ' '.join(str(x) for x in s); print(msg, flush=True); log.write(msg + '\n'); log.flush()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); dev = torch.device('cuda'); feat = features()
    if os.environ.get('GPU_FRAC'): torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_FRAC']))
    tr = Shards(sorted(glob.glob(os.path.join(a.data, 'train_*.npz')))); va = Shards(sorted(glob.glob(os.path.join(a.data, 'val_*.npz'))))
    P(f'train {len(tr.label)} games {len(tr.act)} positions, val {len(va.label)} games {len(va.act)} positions')
    model = HSLRank(dev); ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema), use_buffers=True) if a.ema > 0 else None
    if a.freeze_blocks:
        for p in list(model.net.conv_spatial.parameters()) + list(model.net.linear_global.parameters()) + list(model.net.metadata_encoder.parameters()): p.requires_grad_(False)
        for b in model.net.blocks[:a.freeze_blocks]:
            for p in b.parameters(): p.requires_grad_(False)
    trunk_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith('head.')]
    opt = torch.optim.AdamW([{'params': trunk_params, 'lr': a.lr}, {'params': list(model.head.parameters()), 'lr': a.head_lr}], weight_decay=a.wd, betas=(0.9, 0.99))
    total = a.epochs * a.steps; warm = max(1, min(300, total // 20)); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1, s / total))))
    P(f'trainable {sum(p.numel() for p in trunk_params) / 1e6:.1f}M trunk + {sum(p.numel() for p in model.head.parameters()) / 1e6:.2f}M head; {a.bags} bags x {a.moves} moves per step')
    start = 0; best = -1; beta_ref = torch.zeros(NUM_CLASSES, device=dev); seen = False
    if a.resume:
        ck = torch.load(a.resume, map_location='cpu', weights_only=False); model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); start = ck['epoch']; best = ck['best']
        if ema is not None and ck.get('ema') is not None: ema.module.load_state_dict(ck['ema'])
        beta_ref = torch.as_tensor(ck['beta_ref'], device=dev); seen = True
    hist = []
    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); tl = tb = tc = tbt = 0.0; npos = 0
        for st in range(a.steps):
            X, G, A, y, ptr = batch(tr, rng, a.bags, a.moves, feat); x = torch.from_numpy(X).to(dev, non_blocking=True); g = torch.from_numpy(G).to(dev); act = torch.from_numpy(A).to(dev); yt = torch.from_numpy(y).to(dev); npos += len(X)
            with torch.autocast('cuda', dtype=torch.bfloat16): logits, beta = model(x, g, act)
            logits = logits.float(); beta = beta.float(); tgt = soft_targets(yt, a.eps); pl = torch.as_tensor(ptr, device=dev)
            bl = torch.stack([logits[ptr[i]:ptr[i + 1]].mean(0) for i in range(len(y))]); bb = torch.stack([beta[ptr[i]:ptr[i + 1]].mean() for i in range(len(y))])
            loss_bag = -(tgt * F.log_softmax(bl, 1)).sum(1).mean(); loss_pos = -(torch.repeat_interleave(tgt, pl[1:] - pl[:-1], 0) * F.log_softmax(logits, 1)).sum(1).mean()
            loss_bt, lv = bt_loss(bb, yt); ok = ~torch.isnan(lv); beta_ref[ok] = lv[ok] if not seen else 0.99 * beta_ref[ok] + 0.01 * lv[ok]; seen = True
            loss = loss_bag + a.pos_w * loss_pos + a.bt_w * loss_bt
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
            if ema is not None: ema.update_parameters(model)
            tl += loss.item(); tb += loss_bag.item(); tc += (bl.argmax(1) == yt).float().mean().item(); tbt += loss_bt.item()
            if (st + 1) % 100 == 0: P(f'  ep{ep + 1} step {st + 1}/{a.steps} loss {tl / (st + 1):.4f} bag {tb / (st + 1):.4f} bagacc {tc / (st + 1):.3f} bt {tbt / (st + 1):.3f} lr {sched.get_last_lr()[0]:.2e} {npos / (time.time() - t0):.0f} pos/s')
        em = ema.module if ema is not None else model; m = evaluate(em, va, dev)
        rec = {'epoch': ep + 1, 'train_loss': tl / a.steps, 'train_bag_acc': tc / a.steps, **m, 'minutes': (time.time() - t0) / 60, 'gpu_gb': torch.cuda.max_memory_allocated() / 2**30}; hist.append(rec); P(json.dumps(rec))
        cur = max(m['val_q_score_argmax'], m['val_q_score_decide'])
        if cur > best: best = cur; torch.save({'model': em.state_dict(), 'args': vars(a), 'epoch': ep + 1, 'val': m, 'beta_ref': beta_ref.tolist()}, os.path.join(run, 'best.pt')); P(f'  new best {best:.4f}')
        torch.save({'model': model.state_dict(), 'ema': em.state_dict() if ema is not None else None, 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': ep + 1, 'best': best, 'args': vars(a), 'beta_ref': beta_ref.tolist()}, os.path.join(run, 'last.pt'))
        import pandas as pd; pd.DataFrame(hist).to_csv(os.path.join(run, 'history.csv'), index=False, mode='a' if start and ep == start else 'w', header=not (start and ep > start))
    P(f'done. best {best:.4f}')


if __name__ == '__main__':
    main()
