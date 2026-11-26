"""E29 (2026-11-15), v3 of the player-identity network (see experiments/idnet_lib.py; v1 idnet.py, v2 idnet2.py).
Which labelled training player is the anonymous OPPONENT of a game?  Trained on the TARGET sides of the training games (the player a game is stored under), no rank
labels. Cross-fitted by GAME (5 folds): the opponent side of a game is only scored by a network that has not seen the game. One difference from test games remains:
the network has seen other games of the same pair of players stored under the opponent (at least 7% of the confident training identifications; the test players are
not in the training files) - about +0.0015 of the harness gain (review of 2026-11-15); cross-fitting by player (ID_FOLD=player) does not remove it.
Changes against v2: colour-specific class prototypes and sub-centres (ID_CPROTO, ID_SUB); no EM prior over players (it cost the channel ~10% of its information);
30 epochs by default (12 -> 30 epochs: held-out top-1 0.237 -> 0.277); the configuration is stored next to the weights (<TAG>_spec.json) for idnet_feats.py.
  python experiments/idnet3.py TAG [EPOCHS=30] [ONLYFOLD=-1]
Env: ID_FOLD (game | player: cross-fit by the stackers' PLAYER folds instead - the honest-harness check of 2026-11-15), ID_D (256), ID_LAYERS (4), ID_L (40 plies), ID_BS (2048), ID_SEED (0), ID_CPROTO (1), ID_SUB (1), ID_M (0.2 CosFace margin), ID_S (30 scale), ID_DROP (0.1), ID_LR (1e-3), ID_WD (0.05);
PSEUDO=<oid file of an earlier round> PSEUDO_MIN=0.9: self-training on confidently identified opponent sides (games outside the held-out fold only; the other side's
moves are hidden for them so that no pair of players can be memorised; no rank label is involved); ID_CTXP: share of target sides whose context is hidden too; ID_AUX=1: Go-specific inputs (move offsets, line height, 3x3 shape; idnet_lib.Net.aux_feats).
Output: data_proc/exp/idnet/<TAG>_fold<k>.pt, oid_<TAG>.npz (or oid_<TAG>_f<k>.npz with ONLYFOLD; merge with idnet_merge.py): train [G, 12], test [10000, 12] (summary of
the mean posterior over the folds), test_f [folds, 10000, 12] (one summary per network: the same feature distribution as the training rows; oid_stack.py applies the
channel per network and averages), the 5 most likely players of every opponent side, held-out accuracy."""
import os, sys, time, json
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from idnet_lib import load_games, test_rows, Net, player_probs, score_sides, summarise, player_folds, O, K
TAG = sys.argv[1]; EPOCHS = int(sys.argv[2]) if len(sys.argv) > 2 else 30; ONLY = int(sys.argv[3]) if len(sys.argv) > 3 else -1; E = lambda k, d: os.environ.get(k, d)
PSEUDO = E('PSEUDO', ''); PMIN = float(E('PSEUDO_MIN', '0.9')); CTXP = float(E('ID_CTXP', '0.1' if PSEUDO else '0'))
cfg = dict(L=int(E('ID_L', '40')), D=int(E('ID_D', '256')), NL=int(E('ID_LAYERS', '4')), cproto=int(E('ID_CPROTO', '1')), sub=int(E('ID_SUB', '1')), drop=float(E('ID_DROP', '0.1')), ctx=int(bool(PSEUDO) or CTXP > 0), aux=int(E('ID_AUX', '0')))
BS = int(E('ID_BS', '2048')); S_ = float(E('ID_S', '30')); M_ = float(E('ID_M', '0.2')); LR = float(E('ID_LR', '1e-3')); WD = float(E('ID_WD', '0.05')); dev = 'cuda'; t0 = time.time(); torch.manual_seed(int(E('ID_SEED', '0')))
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
A = load_games(cfg['L']); SEQ, pl, col, fold, NP, onehot, idx = A['SEQ'], A['pl'], A['col'], A['fold'], A['NP'], A['onehot'], A['idx']; G = len(idx); TX, TC, keys = test_rows(cfg['L'])
PFOLD = E('ID_FOLD', 'game') == 'player'   # folds = PLAYER folds of the stackers: the network that scores the games stored under a player has seen none of that player's games
if PFOLD: fold = torch.tensor(player_folds(pl.cpu().numpy(), NP)[pl.cpu().numpy()], device=dev); print('cross-fitting by the PLAYER fold of the storing player (the held-out players are unknown to the network: no target-side accuracy, temperature fixed at 1.25)', flush=True)
json.dump({**cfg, 'fold': 'player' if PFOLD else 'game', 'scale': S_, 'margin': M_, 'epochs': EPOCHS, 'bs': BS, 'lr': LR, 'wd': WD, 'seed': int(E('ID_SEED', '0')), 'pseudo': PSEUDO, 'pseudo_min': PMIN, 'ctxp': CTXP}, open(f'{O}/{TAG}_spec.json', 'w')); print(f'{TAG}: {cfg}, {EPOCHS} epochs, {G} games, {NP} players', flush=True)
def run(tr, model, tc, ty, th):   # tr game rows; tc colour of the side to identify; ty player; th hide the other side's moves (always for pseudo-labelled sides)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD); steps = EPOCHS * (len(tr) // BS); sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=steps, pct_start=.1)
    for ep in range(EPOCHS):
        perm = torch.randperm(len(tr), device=dev); tot = 0.; model.train()
        for b in range(len(tr) // BS):
            jj = perm[b * BS:(b + 1) * BS]; ii = tr[jj]; c = tc[jj]; hide = (th[jj] | (torch.rand(len(jj), device=dev) < CTXP)) if cfg['ctx'] else None
            with torch.autocast('cuda', dtype=torch.bfloat16): z = model.logits(model.emb(SEQ[ii], c, hide), c)
            y = ty[jj]; z = S_ * (z.float() - M_ * nn.functional.one_hot(y, NP)); loss = nn.functional.cross_entropy(z, y); opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step(); tot += loss.item()
        if ep % 5 == 4 or ep == EPOCHS - 1: print(f'    epoch {ep + 1}/{EPOCHS} loss {tot / (len(tr) // BS):.3f}  ({time.time() - t0:.0f}s)', flush=True)
def fit_temp(model, x, c, y):   # softmax temperature by NLL on unseen target sides
    best = (1e9, 1.0)
    for t in (0.8, 1.0, 1.25, 1.5, 2.0, 2.5):
        nll = -torch.log(player_probs([model], x, c, temp=t, scale=S_).gather(1, y[:, None]) + 1e-12).mean().item(); best = min(best, (nll, t))
    return best[1], best[0]
if PSEUDO:   # self-training: opponent sides that an earlier round identified with posterior >= PMIN (each by the network of its own game fold) become extra examples of that player
    po = np.load(PSEUDO); assert (po['idx'] == idx).all(); psel = torch.tensor(np.flatnonzero(po['topp'][:, 0] >= PMIN), device=dev); pply = torch.tensor(po['topi'][:, 0].astype(np.int64), device=dev)[psel]; print(f'self-training: {len(psel)} opponent sides with player posterior >= {PMIN} from {PSEUDO}; the other side is hidden for them; context hidden at random for {CTXP:.2f} of the target sides', flush=True)
TRAIN = np.zeros((G, 12), np.float32); TOPI = np.zeros((G, 5), np.int32); TOPP = np.zeros((G, 5), np.float32); PT = torch.zeros((len(keys), NP), device=dev); acc = []; nf = 0; temps = []; TESTF = []
for k in range(K):
    if ONLY >= 0 and k != ONLY: continue
    tr = torch.nonzero(fold != k)[:, 0]; te = torch.nonzero(fold == k)[:, 0]; model = Net(NP, **cfg).to(dev); tc, ty, th = col[tr], pl[tr], torch.zeros(len(tr), dtype=torch.bool, device=dev); nt = len(tr)
    if PSEUDO: m_ = fold[psel] != k; tr = torch.cat([tr, psel[m_]]); tc = torch.cat([tc, 1 - col[psel[m_]]]); ty = torch.cat([ty, pply[m_]]); th = torch.cat([th, torch.ones(int(m_.sum()), dtype=torch.bool, device=dev)])   # only games outside this fold
    print(f'fold {k}: train {nt} target sides + {len(tr) - nt} pseudo-labelled opponent sides, held-out games {len(te)}', flush=True); run(tr, model, tc, ty, th)
    sub = te[torch.randperm(len(te), device=dev)[:60000]]; temp, nll = (1.25, float('nan')) if PFOLD else fit_temp(model, SEQ[sub], col[sub], pl[sub]); temps.append(temp)
    r = score_sides([model], SEQ[te], col[te], onehot, y=pl[te], temp=temp, scale=S_); cb = (col[te] == 0).cpu().numpy(); hi = r['conf'] >= np.quantile(r['conf'], .9); acc.append((r['top1'], r['top5'], r['hit'][cb].mean(), r['hit'][~cb].mean(), r['hit'][hi].mean(), r['nll']))
    print(f'  temperature {temp} | held-out TARGET sides ({NP} players): top-1 {r["top1"]:.3f} top-5 {r["top5"]:.3f} | as Black {acc[-1][2]:.3f} as White {acc[-1][3]:.3f} | 10% most confident {acc[-1][4]:.3f} | NLL {r["nll"]:.3f}  ({time.time() - t0:.0f}s)', flush=True)
    r2 = score_sides([model], SEQ[te], 1 - col[te], onehot, excl=pl[te], temp=temp, scale=S_); ten = te.cpu().numpy(); TRAIN[ten] = r2['summ']; TOPI[ten] = r2['topi']; TOPP[ten] = r2['topp']
    Pq = player_probs([model], TX, TC, temp=temp, scale=S_); TESTF.append(summarise(Pq, onehot)); PT += Pq; del Pq; nf += 1; torch.save(model.state_dict(), f'{O}/{TAG}_fold{k}.pt'); del model
PT /= nf; tt = PT.topk(5, 1); name = f'{O}/oid_{TAG}{"" if ONLY < 0 else "_f" + str(ONLY)}.npz'
np.savez(name, idx=idx, train=TRAIN, test=summarise(PT, onehot), test_key=keys, base=np.bincount(A['plab'], minlength=10) / NP, fold=fold.cpu().numpy(), acc=np.array(acc), topi=TOPI, topp=TOPP, test_topi=tt.indices.cpu().numpy().astype(np.int32), test_topp=tt.values.cpu().numpy(), plab=A['plab'], temp=np.array(temps), test_f=np.stack(TESTF))
m_ = (fold.cpu().numpy() == ONLY) if ONLY >= 0 else np.ones(G, bool); print(f'done ({time.time() - t0:.0f}s): {name}; mean held-out top-1 {np.mean([a[0] for a in acc]):.3f}; largest player posterior of the opponent sides: training mean {TRAIN[m_, 10].mean():.3f}, > .9 {np.mean(TRAIN[m_, 10] > .9):.3f} | test mean {summarise(PT, onehot)[:, 10].mean():.3f}, > .9 {np.mean(summarise(PT, onehot)[:, 10] > .9):.3f}', flush=True)
