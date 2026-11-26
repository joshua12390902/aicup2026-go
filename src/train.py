"""Train per-position RankNet with MIL bag loss; evaluate on player-grouped pseudo-queries.
Example: python src/train.py --name v1 --ch 128 --blocks 10 --epochs 20 --steps 2000
Ablation knobs (all default to the v2/v4 behaviour):
  --sched cosine|cawr|wsd  --t0 EPOCHS --tmult M --eta-min F   (cawr = SGDR warm restarts; cycle-end EMA weights saved as cycle*.pt)
  --bagmix ALPHA            bag-level mixup: mix bag logits (= mixing the two bags' positions) and targets with Beta(ALPHA, ALPHA)
  --bagmix-adj              only mix bags whose levels differ by <= 1
  --emd-w W --ce-w W        squared-EMD (CDF) loss weight / CE weight on the bag logits
  --drop-path P             stochastic depth on residual branches
  --opt adamw|sgd
  --libs without --use-opp  liberty planes on target moves only (21 planes, mover flag always 1)"""
import argparse, os, sys, time, json
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import DataLoader
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import NUM_CLASSES, score_metric, decide, plane_count
from data import Packed, BagDataset, collate_bags, query_planes, PROC
from model import RankNet, bag_logits, load_weights

ROOT = os.path.join(os.path.dirname(__file__), '..')
_pk = None


def _qp(args):
    global _pk
    if _pk is None: _pk = Packed()
    games, cap, use_opp, libs, side = args
    return query_planes(_pk, games, cap, use_opp=use_opp, libs=libs, side=side)


def build_eval(pk, split, n_queries, cap, nproc, seed=0, use_opp=False, libs=False, side='both'):
    rng = np.random.default_rng(seed)
    q_ptr, q_games, q_label = split['q_ptr'], split['q_games'], split['q_label']
    nq = len(q_label); pick = np.sort(rng.choice(nq, min(n_queries, nq), replace=False)) if n_queries else np.arange(nq)
    jobs = [(q_games[q_ptr[i]:q_ptr[i + 1]], cap, use_opp, libs, side) for i in pick]
    with Pool(nproc) as pool:
        res = pool.map(_qp, jobs, chunksize=8)
    X = np.concatenate([r[0] for r in res]); gptrs = [r[1] for r in res]
    return X, gptrs, q_label[pick]


def soft_targets(y, eps=0.1):
    t = torch.zeros(len(y), NUM_CLASSES, device=y.device)
    t[torch.arange(len(y)), y] = 1.0
    sm = torch.zeros_like(t)
    sm[:, 1:] += t[:, :-1] * eps; sm[:, :-1] += t[:, 1:] * eps
    t = t * (1 - 2 * eps) + sm
    return t / t.sum(1, keepdim=True)


def emd2_loss(logits, tgt):
    """Squared earth mover's distance between predicted and target distributions over ordered classes (Hou et al. 2016)."""
    cp = F.softmax(logits, 1).cumsum(1); ct = tgt.cumsum(1)
    return ((cp - ct) ** 2).sum(1).mean()


def make_lr_lambda(a, total, steps_per_epoch):
    warm = a.warm if a.warm > 0 else min(500, total // 20)
    if a.sched == 'cosine':
        cyc = lambda s: 0.5 * (1 + np.cos(np.pi * min(1, s / total)))
    elif a.sched == 'wsd':  # warmup-stable-decay: constant, then linear cooldown over the last fraction
        cd = max(1, int(total * a.cooldown))
        cyc = lambda s: 1.0 if s < total - cd else max(0.0, (total - s) / cd)
    elif a.sched == 'cawr':
        bounds = []; start = 0; L = int(a.t0 * steps_per_epoch)
        while start < total:
            bounds.append((start, L)); start += L; L = max(1, int(round(L * a.tmult)))
        def cyc(s):
            for st, ln in bounds:
                if s < st + ln:
                    return a.eta_min + (1 - a.eta_min) * 0.5 * (1 + np.cos(np.pi * (s - st) / ln))
            return a.eta_min
        a._cycle_ends = [st + ln for st, ln in bounds]
    else:
        raise ValueError(a.sched)
    return lambda s: min(1, (s + 1) / warm) * cyc(s)


@torch.no_grad()
def predict_positions(model, X, dev, bs=2048, with_beta=False):
    model.eval(); out = []; bet = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(dev, non_blocking=True).float().contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            if with_beta:
                l, _, b = model.forward_all(xb); out.append(l.float().cpu()); bet.append(b.float().cpu())
            else:
                out.append(model(xb).float().cpu())
    return (torch.cat(out).numpy(), torch.cat(bet).numpy()) if with_beta else torch.cat(out).numpy()


def bt_loss(beta_bag, y):
    """Chained softmax of Chen et al. (ICLR 2025): the mean beta of each level present in the batch must beat every weaker level.
    beta_bag [B], y [B] (0 = weakest). Returns loss, per-level means [C] (nan where absent)."""
    C = NUM_CLASSES; lv = torch.full((C,), float('nan'), device=beta_bag.device)
    for k in range(C):
        m = y == k
        if m.any(): lv[k] = beta_bag[m].mean()
    ok = ~torch.isnan(lv); idx = torch.nonzero(ok).flatten(); b = lv[idx]; loss = 0.0
    for i in range(1, len(idx)):
        loss = loss - (b[i] - torch.logsumexp(b[:i + 1], 0))
    return loss / max(1, len(idx) - 1), lv.detach()


def aggregate(logits, gptrs):
    """logits over all positions of all queries -> per-query probs via mean logits per game then mean over games."""
    probs = []; off = 0
    for gp in gptrs:
        n = gp[-1]; L = logits[off:off + n]; off += n
        game_logits = np.stack([L[gp[i]:gp[i + 1]].mean(0) for i in range(len(gp) - 1)])
        q = game_logits.mean(0); q = np.exp(q - q.max()); probs.append(q / q.sum())
    return np.stack(probs)


def evaluate(model, X, gptrs, y, dev, beta_ref=None):
    if beta_ref is None:
        logits = predict_positions(model, X, dev)
    else:
        logits, beta = predict_positions(model, X, dev, with_beta=True)
    probs = aggregate(logits, gptrs)
    am = probs.argmax(1); dc = decide(probs)
    macro = float(np.mean([score_metric(dc[y == k], y[y == k]) for k in range(NUM_CLASSES) if (y == k).any()]))
    out = {'val_score_argmax': score_metric(am, y), 'val_score_decide': score_metric(dc, y), 'val_macro_decide': macro,
           'val_acc': float((am == y).mean()), 'val_pos_acc': float((logits.argmax(1) == np.repeat(y, [g[-1] for g in gptrs])).mean())}
    if beta_ref is not None:  # strength score: mean beta over every position of the query, nearest level reference (training-stream EMA)
        bq = []; off = 0
        for gp in gptrs: bq.append(beta[off:off + gp[-1]].mean()); off += gp[-1]
        ref = np.asarray(beta_ref); pb = np.argmin(np.abs(np.asarray(bq)[:, None] - ref[None]), 1)
        out.update({'val_beta_score': score_metric(pb, y), 'val_beta_acc': float((pb == y).mean()), 'beta_ref_span': float(ref[-1] - ref[0])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True); ap.add_argument('--ch', type=int, default=128); ap.add_argument('--blocks', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=20); ap.add_argument('--steps', type=int, default=2000); ap.add_argument('--bags', type=int, default=16)
    ap.add_argument('--games-min', type=int, default=2); ap.add_argument('--games-max', type=int, default=8); ap.add_argument('--moves', type=int, default=16)
    ap.add_argument('--lr', type=float, default=5e-4); ap.add_argument('--wd', type=float, default=1e-4); ap.add_argument('--pos-w', type=float, default=0.3)
    ap.add_argument('--eps', type=float, default=0.1); ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--eval-queries', type=int, default=1500); ap.add_argument('--eval-cap', type=int, default=32); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--resume', default=''); ap.add_argument('--no-aug', action='store_true'); ap.add_argument('--use-opp', action='store_true', help='also feed opponent moves (15 planes)'); ap.add_argument('--libs', action='store_true', help='add 6 liberty planes'); ap.add_argument('--ema', type=float, default=0.0, help='EMA decay for eval/saved weights, e.g. 0.9995')
    # ablation knobs
    ap.add_argument('--sched', default='cosine', choices=['cosine', 'cawr', 'wsd']); ap.add_argument('--t0', type=float, default=10, help='cawr: first cycle length in epochs'); ap.add_argument('--tmult', type=float, default=1.0); ap.add_argument('--eta-min', type=float, default=0.0, help='cawr: floor as a fraction of lr')
    ap.add_argument('--warm', type=int, default=0, help='warmup steps (0 = min(500, total/20))'); ap.add_argument('--cooldown', type=float, default=0.2, help='wsd: fraction of steps for linear decay')
    ap.add_argument('--bagmix', type=float, default=0.0, help='Beta(alpha, alpha) bag-level mixup; 0 = off'); ap.add_argument('--bagmix-adj', action='store_true', help='mix only bags with |level diff| <= 1')
    ap.add_argument('--emd-w', type=float, default=0.0); ap.add_argument('--ce-w', type=float, default=1.0)
    ap.add_argument('--drop-path', type=float, default=0.0); ap.add_argument('--opt', default='adamw', choices=['adamw', 'sgd']); ap.add_argument('--clip', type=float, default=2.0)
    ap.add_argument('--head', default='flat', choices=['flat', 'pooled']); ap.add_argument('--wd-filter', action='store_true', help='no weight decay on norm/bias (ndim < 2) parameters')
    ap.add_argument('--policy-w', type=float, default=0.0, help='weight of the auxiliary next-move policy loss')
    ap.add_argument('--bt-w', type=float, default=0.0, help='weight of the Bradley-Terry strength loss (chained softmax over the levels present in the batch, bag betas averaged per level)')
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    run = os.path.join(ROOT, 'runs', a.name); os.makedirs(run, exist_ok=True)
    json.dump(vars(a), open(os.path.join(run, 'args.json'), 'w'), indent=1)
    log = open(os.path.join(run, 'log.txt'), 'a')
    def P(*s):
        msg = ' '.join(str(x) for x in s); print(msg, flush=True); log.write(msg + '\n'); log.flush()
    dev = torch.device('cuda')
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True  # fp32 matmuls/convs on tensor cores (forward already runs in bf16 autocast)
    if os.environ.get('GPU_FRAC'):  # cap the caching allocator so several runs share one GPU (it frees cache and retries at the cap)
        torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_FRAC']))
    pk = Packed(); split = np.load(os.path.join(PROC, 'split.npz'))
    t0 = time.time()
    Xv, gptrs, yv = build_eval(pk, split, a.eval_queries, a.eval_cap, min(a.workers, 16), a.seed, a.use_opp, a.libs)
    P(f'eval set: {len(yv)} queries, {len(Xv)} positions, built in {time.time()-t0:.0f}s')
    ds = BagDataset(pk, split['train_idx'], (a.games_min, a.games_max), a.moves, a.seed, augment=not a.no_aug, use_opp=a.use_opp, libs=a.libs)
    dl = DataLoader(ds, batch_size=a.bags, collate_fn=collate_bags, num_workers=a.workers, pin_memory=True, prefetch_factor=4, persistent_workers=True)
    model = RankNet(a.ch, a.blocks, in_planes=plane_count(a.use_opp, a.libs), drop_path=a.drop_path, head=a.head).to(dev).to(memory_format=torch.channels_last)
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema), use_buffers=True) if a.ema > 0 else None
    P(f'params {sum(p.numel() for p in model.parameters())/1e6:.2f}M  planes {plane_count(a.use_opp, a.libs)}')
    if a.wd_filter:
        groups = [{'params': [p for p in model.parameters() if p.ndim >= 2], 'weight_decay': a.wd}, {'params': [p for p in model.parameters() if p.ndim < 2], 'weight_decay': 0.0}]
    else:
        groups = [{'params': list(model.parameters()), 'weight_decay': a.wd}]
    if a.opt == 'adamw':
        opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.99))
    else:
        opt = torch.optim.SGD(groups, lr=a.lr, momentum=0.9, nesterov=True)
    total = a.epochs * a.steps
    sched = torch.optim.lr_scheduler.LambdaLR(opt, make_lr_lambda(a, total, a.steps))
    cycle_ends = set(getattr(a, '_cycle_ends', []))
    start_ep = 0; best = -1; beta_ref = torch.zeros(NUM_CLASSES, device=dev); beta_seen = False
    if a.resume:
        ck = torch.load(a.resume, map_location='cpu', weights_only=False); load_weights(model, ck['model'])  # our own checkpoint; 'best' is a numpy scalar
        if ck.get('beta_ref') is not None: beta_ref = torch.as_tensor(ck['beta_ref'], device=dev); beta_seen = True
        if ema is not None and ck.get('ema') is not None: load_weights(ema.module, ck['ema'])
        opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); start_ep = ck['epoch']; best = ck.get('best', -1)
    it = iter(dl); hist = []
    for ep in range(start_ep, a.epochs):
        model.train(); t0 = time.time(); tl = tb = tc = tp = tbt = 0.0; npos = 0; tdata = 0.0
        for st in range(a.steps):
            td = time.time(); x, y, ptr, nxt = next(it); tdata += time.time() - td
            x = x.to(dev, non_blocking=True).float().contiguous(memory_format=torch.channels_last); y = y.to(dev); npos += len(x)
            tgt = soft_targets(y, a.eps)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if a.bt_w > 0:
                    logits, pol, beta = model.forward_all(x)
                elif a.policy_w > 0:
                    logits, pol = model.forward_aux(x)
                else:
                    logits = model(x)
            logits = logits.float()
            loss_bt = torch.zeros((), device=dev)
            if a.bt_w > 0:
                loss_bt, lv = bt_loss(bag_logits(beta.float()[:, None], ptr.tolist())[:, 0], y)
                ok = ~torch.isnan(lv); beta_ref[ok] = lv[ok] if not beta_seen else 0.99 * beta_ref[ok] + 0.01 * lv[ok]; beta_seen = True
            loss_pol = torch.zeros((), device=dev)
            if a.policy_w > 0:
                nxt = nxt.to(dev); ok = nxt >= 0
                if ok.any(): loss_pol = F.cross_entropy(pol.float()[ok], nxt[ok])
            bl = bag_logits(logits, ptr.tolist())
            bl_l, tgt_l = bl, tgt
            if a.bagmix > 0:
                B = len(y); perm = torch.randperm(B, device=dev)
                lam = torch.distributions.Beta(a.bagmix, a.bagmix).sample((B,)).to(dev)
                if a.bagmix_adj:
                    lam = torch.where((y - y[perm]).abs() <= 1, lam, torch.ones_like(lam))
                lam = lam[:, None]
                bl_l = lam * bl + (1 - lam) * bl[perm]; tgt_l = lam * tgt + (1 - lam) * tgt[perm]
            loss_bag = a.ce_w * (-(tgt_l * F.log_softmax(bl_l, 1)).sum(1).mean())
            if a.emd_w > 0: loss_bag = loss_bag + a.emd_w * emd2_loss(bl_l, tgt_l)
            pos_tgt = torch.repeat_interleave(tgt, (ptr[1:] - ptr[:-1]).to(dev), 0)
            loss_pos = -(pos_tgt * F.log_softmax(logits, 1)).sum(1).mean()
            loss = loss_bag + a.pos_w * loss_pos + a.policy_w * loss_pol + a.bt_w * loss_bt
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip); opt.step(); sched.step()
            if ema is not None: ema.update_parameters(model)
            tl += loss.item(); tb += loss_bag.item(); tc += (bl.argmax(1) == y).float().mean().item(); tp += loss_pol.item(); tbt += loss_bt.item()
            if (st + 1) % 200 == 0:
                P(f'  ep{ep+1} step {st+1}/{a.steps} loss {tl/(st+1):.4f} bag {tb/(st+1):.4f} bagacc {tc/(st+1):.3f} pol {tp/(st+1):.3f} bt {tbt/(st+1):.3f} lr {sched.get_last_lr()[0]:.2e} {npos/(time.time()-t0):.0f} pos/s data-wait {tdata/(time.time()-t0)*100:.0f}%')
        em = ema.module if ema is not None else model
        m = evaluate(em, Xv, gptrs, yv, dev, beta_ref.tolist() if a.bt_w > 0 else None)
        rec = {'epoch': ep + 1, 'train_loss': tl / a.steps, 'train_bag_acc': tc / a.steps, **m, 'minutes': (time.time() - t0) / 60, 'lr': sched.get_last_lr()[0], 'gpu_gb': torch.cuda.max_memory_allocated() / 2**30}; hist.append(rec)
        P(json.dumps(rec))
        cur = max(m['val_score_decide'], m['val_score_argmax'])
        if cur > best:
            best = cur; torch.save({'model': em.state_dict(), 'args': vars(a), 'epoch': ep + 1, 'val': m, 'beta_ref': beta_ref.tolist()}, os.path.join(run, 'best.pt')); P(f'  new best {best:.4f}')
        if (ep + 1) * a.steps in cycle_ends:
            torch.save({'model': em.state_dict(), 'args': vars(a), 'epoch': ep + 1, 'val': m}, os.path.join(run, f'cycle_ep{ep+1}.pt')); P(f'  saved cycle checkpoint at epoch {ep+1}')
        torch.save({'model': model.state_dict(), 'ema': ema.module.state_dict() if ema is not None else None, 'opt': opt.state_dict(), 'sched': sched.state_dict(), 'epoch': ep + 1, 'best': best, 'args': vars(a), 'beta_ref': beta_ref.tolist()}, os.path.join(run, 'last.pt'))
        import pandas as pd; pd.DataFrame(hist).to_csv(os.path.join(run, 'history.csv'), index=False)
    torch.save({'model': (ema.module if ema is not None else model).state_dict(), 'args': vars(a), 'epoch': a.epochs, 'val': m, 'beta_ref': beta_ref.tolist()}, os.path.join(run, 'final.pt'))
    P(f'done. best val score {best:.4f}')


if __name__ == '__main__':
    main()
