"""E35c (2026-11-15 night): training of the second board-aware identity network (experiments/midnet2_lib.py). Target sides of the games outside a GAME fold (the
folds of idnet_lib.load_games), player ids only. Each step: MD_BS sides x MD_K random own moves of the side (plies 2 .. P-1), one random board symmetry per side.
  python experiments/midnet2.py TAG [EPOCHS=20] [ONLYFOLD=-1]       -> data_proc/exp/idnet/<TAG>_fold<k>.pt, <TAG>_spec.json (kind 'mid2')
Env: MD_P (320), MD_D (256), MD_LAYERS (4), MD_WIN (9), MD_HID (768), MD_TOKL (1), MD_DROP (0.1), MD_K (96), MD_BS (1024), MD_LR (1e-3), MD_WD (0.05), MD_SEED (0),
     MD_STEPS (0: smoke test - stop after that many steps and print the speed), MD_EXCL (-1; 2026-11-18 data-size pilot: a second game fold left out of the training set),
     MD_INIT ('' ; 2026-11-19 warm restart: start every fold from the weights of that tag's same fold, same architecture, and run one more learning-rate cycle)
     MD_FAST (0; 2026-11-19: 1 = faster training step with the same mathematics - the window EmbeddingBag as a dense multi-hot matrix product (fp32) and the whole
              forward pass compiled with torch.compile; the weights file is the same format, evaluation and scoring are unchanged)
Scoring / fusion: experiments/idnet_nbfuse.py with MID=<TAG>[,<TAG2>...]."""
import os, sys, time, json
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from midnet2_lib import Games, MidNet2, mid2_logp, ND, ROOT, NC
TAG = sys.argv[1]; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 20; ONLY = int(sys.argv[3]) if len(sys.argv) > 3 else -1; E = lambda k, d: os.environ.get(k, d); O = f'{ROOT}/data_proc/exp/idnet'
cfg = dict(P=int(E('MD_P', '320')), D=int(E('MD_D', '256')), NL=int(E('MD_LAYERS', '4')), win=int(E('MD_WIN', '9')), hid=int(E('MD_HID', '768')), tokl=int(E('MD_TOKL', '1')), drop=float(E('MD_DROP', '0.1')))
KT = int(E('MD_K', '96')); BS = int(E('MD_BS', '1024')); S_ = 30.; M_ = .2; LR = float(E('MD_LR', '1e-3')); WD = float(E('MD_WD', '0.05')); SMOKE = int(E('MD_STEPS', '0')); EXCL = int(E('MD_EXCL', '-1')); INIT = E('MD_INIT', ''); FAST = int(E('MD_FAST', '0')); dev = 'cuda'; t0 = time.time(); torch.manual_seed(int(E('MD_SEED', '0')))
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
g = np.load(f'{ROOT}/data_proc/v11/games.npz'); md = np.load(f'{ND}/md_p{cfg["P"]}.npz'); idx = md['idx']; G = len(idx)
pl = torch.tensor(g['player'][idx].astype(np.int64), device=dev); col = torch.tensor(g['color'][idx].astype(np.int64), device=dev); NP = int(pl.max()) + 1; fold = torch.tensor((idx.astype(np.int64) * 2654435761 % 1000003) % 5, device=dev)   # the game folds of idnet_lib.load_games
gm = Games(md['M'], md['DEATH'], md['n'], cfg['win'], dev); del md
if not SMOKE: json.dump({**cfg, 'kind': 'mid2', 'K': KT, 'bs': BS, 'scale': S_, 'margin': M_, 'epochs': EPOCHS, 'lr': LR, 'wd': WD, 'seed': int(E('MD_SEED', '0')), 'excl': EXCL, 'init': INIT, 'fast': FAST}, open(f'{O}/{TAG}_spec.json', 'w'))
print(f'{TAG}: {cfg}, {KT} moves a side, batch {BS}, {EPOCHS} epochs, {G} games, {NP} players', flush=True)
def evaluate(model, sub):
    lp = mid2_logp(model, gm, sub, col[sub], S_); y = pl[sub]; return float((lp.argmax(1) == y).float().mean()), float(-lp.gather(1, y[:, None]).mean()), float((lp.topk(5, 1).indices == y[:, None]).any(1).float().mean())
for k in range(5):
    if ONLY >= 0 and k != ONLY: continue
    tr = torch.nonzero((fold != k) & (fold != EXCL))[:, 0]; te = torch.nonzero(fold == k)[:, 0]; model = MidNet2(NP, **cfg).to(dev); sub = te[torch.randperm(len(te), generator=torch.Generator().manual_seed(7)).to(dev)[:20000]]
    if INIT: model.load_state_dict(torch.load(f'{O}/{INIT}_fold{k}.pt', map_location=dev, weights_only=True)); a = evaluate(model, sub); print(f'fold {k}: initialised from {INIT}_fold{k}.pt (held-out target sides top-1 {a[0]:.4f} NLL {a[1]:.3f})', flush=True)
    def loss_fn(tk, ok, c, y, model=model):   # MD_FAST: the same computation as model.logits(model.emb(tk, ok, c)) + the margin loss, with the window embedding as a matrix product
        B, K, C = tk['win'].shape; oh = torch.zeros(B * K, NC * C, device=y.device); oh.scatter_(1, (tk['win'].long() + model.coff[None, None, :]).view(B * K, C), 1.); h = (oh @ model.cell.weight).view(B, K, -1)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            for f in model.fe: h = h + model.fe[f](tk[f])
            h = model.enc(torch.cat([model.cls(c)[:, None], model.tok(h)], 1), src_key_padding_mask=torch.cat([torch.zeros((B, 1), dtype=torch.bool, device=y.device), ~ok], 1)); z = model.logits(nn.functional.normalize(model.out(h[:, 0]), dim=1))
        return nn.functional.cross_entropy(S_ * (z.float() - M_ * nn.functional.one_hot(y, NP)), y)
    if FAST: loss_fn = torch.compile(loss_fn)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD); spe = len(tr) // BS; sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * spe, pct_start=.1); step = 0
    print(f'fold {k}: train {len(tr)} target sides ({spe} steps an epoch), held-out games {len(te)}; parameters {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M', flush=True)
    for ep in range(EPOCHS):
        perm = torch.randperm(len(tr), device=dev); tot = 0.; model.train()
        for b in range(spe):
            rows = tr[perm[b * BS:(b + 1) * BS]]; c = col[rows]; y = pl[rows]; t, ok = gm.slots(rows, c, K=KT); tk = gm.tokens(rows, t, torch.randint(0, 8, (len(rows),), device=dev))
            if FAST: loss = loss_fn(tk, ok, c, y)
            else:
                with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(tk, ok, c))
                z = S_ * (z.float() - M_ * nn.functional.one_hot(y, NP)); loss = nn.functional.cross_entropy(z, y)
            opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step(); tot += loss.item(); step += 1
            if SMOKE and step == SMOKE: print(f'smoke test: {SMOKE} steps in {time.time() - t0:.0f}s -> {(time.time() - t0) / SMOKE * spe / 60:.1f} min an epoch (including start-up); loss {tot / SMOKE:.3f}', flush=True); sys.exit(0)
        if ep % 2 == 1 or ep == EPOCHS - 1: a = evaluate(model, sub); print(f'    epoch {ep + 1}/{EPOCHS} loss {tot / spe:.3f} | held-out target sides, this network alone: top-1 {a[0]:.4f} top-5 {a[2]:.4f} NLL {a[1]:.3f}  ({time.time() - t0:.0f}s)', flush=True)
        else: print(f'    epoch {ep + 1}/{EPOCHS} loss {tot / spe:.3f}  ({time.time() - t0:.0f}s)', flush=True)
    torch.save(model.state_dict(), f'{O}/{TAG}_fold{k}.pt'); del model, opt
print(f'done ({time.time() - t0:.0f}s)')
