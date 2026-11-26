"""E35b (2026-11-15): training of the MIDDLE-GAME identity network (experiments/midnet_lib.py). Which labelled training player made the moves of one side in
plies 41-240?  Trained on the TARGET sides (the player a game is stored under) of the games outside a GAME fold - the folds of the opening networks
(idnet_lib.load_games) - with player ids only, no rank labels. Each step: MD_BS sides x MD_K random own moves of the side, one random board symmetry per side.
  python experiments/midnet.py TAG [EPOCHS=20] [ONLYFOLD=-1]        -> data_proc/exp/idnet/<TAG>_fold<k>.pt, <TAG>_spec.json (kind 'mid'), log of held-out accuracy
Env: MD_D (256), MD_LAYERS (4), MD_WIN (9), MD_HID (768), MD_DROP (0.1), MD_K (64), MD_BS (1024), MD_LR (1e-3), MD_WD (0.05), MD_FACT (geo,shp,den), MD_SEED (0),
     MD_STEPS (0: smoke test - stop after that many steps and print the speed)
Scoring / fusion with the opening networks and the naive-Bayes term: experiments/idnet_nbfuse.py with MID=<TAG>."""
import os, sys, time, json
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from midnet_lib import Boards, MidNet, side_tokens, mid_logp, ND, P0, ROOT
TAG = sys.argv[1]; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 20; ONLY = int(sys.argv[3]) if len(sys.argv) > 3 else -1; E = lambda k, d: os.environ.get(k, d); O = f'{ROOT}/data_proc/exp/idnet'
cfg = dict(D=int(E('MD_D', '256')), NL=int(E('MD_LAYERS', '4')), win=int(E('MD_WIN', '9')), hid=int(E('MD_HID', '768')), drop=float(E('MD_DROP', '0.1'))); FACT = E('MD_FACT', 'geo,shp,den').split(',')
KT = int(E('MD_K', '64')); BS = int(E('MD_BS', '1024')); S_ = 30.; M_ = .2; LR = float(E('MD_LR', '1e-3')); WD = float(E('MD_WD', '0.05')); SMOKE = int(E('MD_STEPS', '0')); dev = 'cuda'; t0 = time.time(); torch.manual_seed(int(E('MD_SEED', '0')))
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
g = np.load(f'{ROOT}/data_proc/v11/games.npz'); md = np.load(f'{ND}/md_p240.npz'); idx = md['idx']; Fz = np.load(f'{ND}/feats_p240.npz'); assert (Fz['idx'] == idx).all(); G = len(idx)
pl = torch.tensor(g['player'][idx].astype(np.int64), device=dev); col = torch.tensor(g['color'][idx].astype(np.int64), device=dev); NP = int(pl.max()) + 1; fold = torch.tensor((idx.astype(np.int64) * 2654435761 % 1000003) % 5, device=dev)   # the game folds of idnet_lib.load_games
V = {'geo': 180, 'shp': int(Fz['n_can']), 'den': 98}; V = {f: V[f] for f in FACT}
def gpu(a): a = a.astype(np.int32); a[a == 65535] = -1; return torch.tensor(a.astype(np.int16), device=dev)
X = {f: gpu(Fz[f]) for f in FACT}; del Fz; bd = Boards(md['M'], md['DEATH'], cfg['win'], dev); del md
json.dump({**cfg, 'kind': 'mid', 'factors': FACT, 'V': V, 'K': KT, 'bs': BS, 'scale': S_, 'margin': M_, 'epochs': EPOCHS, 'lr': LR, 'wd': WD, 'seed': int(E('MD_SEED', '0'))}, open(f'{O}/{TAG}_spec.json', 'w')); print(f'{TAG}: {cfg}, factors {FACT}, {KT} moves a side, batch {BS}, {EPOCHS} epochs, {G} games, {NP} players', flush=True)
def evaluate(model, sub):
    lp = mid_logp(model, X, bd, sub, col[sub], S_); y = pl[sub]; return float((lp.argmax(1) == y).float().mean()), float(-lp.gather(1, y[:, None]).mean()), float((lp.topk(5, 1).indices == y[:, None]).any(1).float().mean())
for k in range(5):
    if ONLY >= 0 and k != ONLY: continue
    tr = torch.nonzero(fold != k)[:, 0]; te = torch.nonzero(fold == k)[:, 0]; model = MidNet(NP, V, **cfg).to(dev); sub = te[torch.randperm(len(te), generator=torch.Generator().manual_seed(7)).to(dev)[:20000]]
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD); spe = len(tr) // BS; sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * spe, pct_start=.1); step = 0
    print(f'fold {k}: train {len(tr)} target sides ({spe} steps an epoch), held-out games {len(te)}; parameters {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M', flush=True)
    for ep in range(EPOCHS):
        perm = torch.randperm(len(tr), device=dev); tot = 0.; model.train()
        for b in range(spe):
            rows = tr[perm[b * BS:(b + 1) * BS]]; c = col[rows]; y = pl[rows]; sl, ok, fe = side_tokens(X, bd, rows, c, K=KT); t = torch.where(ok, sl + P0, P0 - 1).long(); win = bd.windows(rows, t, torch.randint(0, 8, (len(rows),), device=dev))
            with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(win, fe, sl, ok, c))
            z = S_ * (z.float() - M_ * nn.functional.one_hot(y, NP)); loss = nn.functional.cross_entropy(z, y); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step(); tot += loss.item(); step += 1
            if SMOKE and step == SMOKE: print(f'smoke test: {SMOKE} steps in {time.time() - t0:.0f}s -> {(time.time() - t0) / SMOKE * spe / 60:.1f} min an epoch (including start-up); loss {tot / SMOKE:.3f}', flush=True); sys.exit(0)
        if ep % 2 == 1 or ep == EPOCHS - 1: a = evaluate(model, sub); print(f'    epoch {ep + 1}/{EPOCHS} loss {tot / spe:.3f} | held-out target sides, middle game alone: top-1 {a[0]:.4f} top-5 {a[2]:.4f} NLL {a[1]:.3f}  ({time.time() - t0:.0f}s)', flush=True)
        else: print(f'    epoch {ep + 1}/{EPOCHS} loss {tot / spe:.3f}  ({time.time() - t0:.0f}s)', flush=True)
    torch.save(model.state_dict(), f'{O}/{TAG}_fold{k}.pt'); del model, opt
print(f'done ({time.time() - t0:.0f}s)')
