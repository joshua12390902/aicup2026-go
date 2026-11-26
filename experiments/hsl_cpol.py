"""E11 pilot (PLAN 2026-11-07 17:30, the user's "replace the model from the bottom"): KataGo's human-SL network fine-tuned as a
CLASS-CONDITIONED MOVE MODEL on this competition's games - our own humanSL on the D..6D scale - instead of the 11 KGS-scale rank profiles.
  train:  python experiments/hsl_cpol.py train --name hsl_cpol [--steps 12500 --bs 192 --lr 2e-5]
          data_proc/hsl/train_*.npz (40,000 games of TRAIN-split players, 2.39M target-side positions, experiments/hsl_build.py); loss =
          -log p(played move | metadata with the mover's class), metadata = KGS profile row with the class mapped to 10 consecutive rank
          slots (7k..3d); random symmetry; AdamW + cosine; EMA weights saved to runs/<name>/ema.pt every --every steps with a monitor on
          20k val positions (true-class NLL, mean-class NLL, per-game argmax accuracy of the summed log p over the 10 classes).
  probe:  python experiments/hsl_cpol.py probe --name hsl_cpol [--per-rank 600 --cap 40]
          yardstick of experiments/hsl_meta_probe.py on 6,000 games of VAL-split players (kata_gamesB_val.pkl; disjoint from the fine-tune
          players): per-game mean/std of the per-move log p -> 5-fold-by-player LightGBM single-game accuracy, for (a) the original weights
          with the 11 production profiles, (b) the fine-tuned weights with the 10 class conditions, (c) both. Decision rule (pre-registered):
          (b) >= (a) + 1.0 pt -> full scale (fold-wise fine-tunes, engine extraction with exported weights); otherwise close E11.
Nothing here touches the test set or the production pipeline."""
import argparse, glob, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from hsl import build, meta_row, INV_RANK
from hsl_data import unpack, features, build_many
from hsl_train import Shards, symmetric
from katago.game.board import Board
NUM_CLASSES = 10; SLOTS = ['7k', '6k', '5k', '4k', '3k', '2k', '1k', '1d', '2d', '3d']   # class k (D..6D) -> metadata rank slot (consecutive, monotone)
PROD = ['15k', '8k', '6k', '4k', '3k', '2k', '1k', '1d', '3d', '5d', '7d']               # the production profiles (baseline)
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
META = lambda ranks: np.stack([np.stack([meta_row(INV_RANK[r], Board.BLACK), meta_row(INV_RANK[r], Board.WHITE)]) for r in ranks])   # [R, 2 (mover black/white), 192]


@torch.no_grad()
def logp_all(net, X16, Xg, Aa, MV, M, bs=768):
    """log p(played move) under every metadata row of M [R, 2, d] -> [N, R]."""
    N = len(Aa); out = torch.empty((N, len(M)), device=X16.device); Mt = torch.from_numpy(M).to(X16.device)
    for mv in (0, 1):
        rows = torch.from_numpy(np.flatnonzero(MV == mv)).to(X16.device)
        for r in range(len(M)):
            for k in range(0, len(rows), bs):
                ii = rows[k:k + bs]
                with torch.autocast('cuda', dtype=torch.bfloat16): o = net(X16[ii], Xg[ii], input_meta=Mt[r, mv].expand(len(ii), -1))
                pol = o[0][0].float()[:, 0, :]; out[ii, r] = torch.log_softmax(pol, 1)[torch.arange(len(ii), device=X16.device), Aa[ii]]
    return out.cpu().numpy()


def to_gpu(Bp, G, A, dev):
    N = len(A); X16 = torch.empty((N, 22, 19, 19), dtype=torch.bfloat16, device=dev)
    for k in range(0, N, 20000): X16[k:k + 20000] = torch.from_numpy(unpack(Bp[k:k + 20000])).to(dev).to(torch.bfloat16)
    return X16, torch.from_numpy(G).to(dev), torch.from_numpy(A.astype(np.int64)).to(dev)


def train(a):
    run = f'runs/{a.name}'; os.makedirs(run, exist_ok=True); log = open(f'{run}/log.txt', 'a')
    def P(*s): msg = ' '.join(str(x) for x in s); print(msg, flush=True); log.write(msg + '\n'); log.flush()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed); dev = torch.device('cuda'); feat = features(); t0 = time.time()
    tr = Shards(sorted(glob.glob('data_proc/hsl/train_*.npz'))); va = Shards(sorted(glob.glob('data_proc/hsl/val_*.npz')))
    color = np.load('data_proc/v11/games.npz')['color'].astype(np.int8)   # target colour per packed game (0 black, 1 white) = the mover of every shard position (target-side moves)
    P(f'train {len(tr.label)} games {len(tr.act)} positions ({np.bincount(tr.label).tolist()}), val {len(va.label)} games {len(va.act)} positions')
    M = META(SLOTS); Mt = torch.from_numpy(M).to(dev)   # [10, 2, d]
    net, cfg = build(dev); ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(a.ema), use_buffers=True)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.99)); warm = 300
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps))))
    # monitor set: 20k val positions (first positions of the val shards), both colours as they come
    nv = min(a.monitor, len(va.act)); vsel = np.sort(rng.choice(len(va.act), nv, replace=False)); vg = np.searchsorted(va.gptr, vsel, side='right') - 1
    Xv, Gv, Av = to_gpu(va.bin[vsel], va.glob[vsel], va.act[vsel], dev); MVv = color[va.game[vg]]
    pos_game = np.searchsorted(tr.gptr, np.arange(len(tr.act)), side='right') - 1; pos_lab = tr.label[pos_game]; mover_all = color[tr.game[pos_game]]
    def monitor(m_):
        m_.eval(); LP = logp_all(m_, Xv, Gv, Av, MVv, M); m_.train(); yv = va.label[vg]
        nll_true = -LP[np.arange(nv), yv].mean(); nll_mean = -LP.mean(); S = np.zeros((len(va.label), NUM_CLASSES)); np.add.at(S, vg, LP)
        gs = np.unique(vg); acc = (S[gs].argmax(1) == va.label[gs]).mean(); return dict(nll_true=float(nll_true), nll_mean=float(nll_mean), gap=float(nll_mean - nll_true), game_argmax_acc=float(acc), games=int(len(gs)))
    P('before fine-tune:', json.dumps(monitor(net)))
    net.train(); tl = 0.; n = 0
    for step in range(1, a.steps + 1):
        sel = rng.choice(len(tr.act), a.bs); p = unpack(tr.bin[sel]); act = tr.act[sel]; p, act = symmetric(p, act, int(rng.integers(8)), feat)
        x = torch.from_numpy(p).to(dev, non_blocking=True); g = torch.from_numpy(tr.glob[sel]).to(dev); at = torch.from_numpy(act).to(dev)
        meta = Mt[torch.from_numpy(pos_lab[sel]).to(dev), torch.from_numpy(mover_all[sel].astype(np.int64)).to(dev)]   # [bs, d]
        with torch.autocast('cuda', dtype=torch.bfloat16): o = net(x, g, input_meta=meta)
        loss = F.cross_entropy(o[0][0].float()[:, 0, :], at)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0); opt.step(); sched.step(); ema.update_parameters(net)
        tl += loss.item(); n += 1
        if step % 100 == 0: P(f'  step {step}/{a.steps} nll {tl / n:.4f} lr {sched.get_last_lr()[0]:.2e} {step * a.bs / (time.time() - t0):.0f} pos/s'); tl = 0.; n = 0
        if step % a.every == 0 or step == a.steps:
            r = monitor(ema.module); P(f'  monitor step {step}: {json.dumps(r)}'); torch.save({'model': ema.module.state_dict(), 'step': step, 'monitor': r, 'slots': SLOTS}, f'{run}/ema.pt')
    P(f'done ({(time.time() - t0) / 60:.0f} min)'); print('HSL_CPOL_TRAIN_DONE', flush=True)


def probe(a):
    out = f'data_proc/exp/hsl_cpol'; os.makedirs(out, exist_ok=True); t0 = time.time(); dev = torch.device('cuda')
    T = pd.read_pickle('data_proc/kata_gamesB_val.pkl'); pick = pd.concat([g.sample(min(a.per_rank, len(g)), random_state=0) for _, g in T.groupby('label')]).sample(frac=1, random_state=1)
    games = pick['key'].astype(int).values; y_all = pick['label'].astype(int).values; player_all = pick['player'].values; print(len(games), 'val-player games', np.bincount(y_all).tolist(), flush=True)
    pos_f = f'{out}/positions.npz'
    if not os.path.exists(pos_f):
        B, G, A, MV, GI = [], [], [], [], []
        for g, b, gl, act, mover in build_many(games, a.cap, 'target', nproc=12):
            if len(act) == 0: continue
            B.append(b); G.append(gl); A.append(act); MV.append(mover); GI.append(np.full(len(act), g))
        np.savez(pos_f, B=np.concatenate(B), G=np.concatenate(G), A=np.concatenate(A), MV=np.concatenate(MV), GI=np.concatenate(GI)); print(f'positions built ({time.time() - t0:.0f}s)', flush=True)
    z = np.load(pos_f); X16, Xg, Aa = to_gpu(z['B'], z['G'], z['A'], dev); MV, GI = z['MV'], z['GI']; N = len(GI); print(N, 'positions', flush=True)
    net, cfg = build(dev); net.eval()
    f0 = f'{out}/lp_base.npy'
    if not os.path.exists(f0): np.save(f0, logp_all(net, X16, Xg, Aa, MV, META(PROD))); print(f'baseline log p ({time.time() - t0:.0f}s)', flush=True)
    ck = torch.load(f'runs/{a.name}/ema.pt', map_location='cpu', weights_only=True); net.load_state_dict(ck['model']); net.eval()
    f1 = f'{out}/lp_{a.name}.npy'
    if not os.path.exists(f1): np.save(f1, logp_all(net, X16, Xg, Aa, MV, META(ck['slots']))); print(f'fine-tuned log p ({time.time() - t0:.0f}s)', flush=True)
    LP0, LP1 = np.load(f0), np.load(f1)
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedGroupKFold
    keys, inv = np.unique(GI, return_inverse=True); ng = len(keys); cnt = np.bincount(inv, minlength=ng).astype(np.float32)
    lab = pd.Series(y_all, index=games).loc[keys].values; pl = pd.Series(player_all, index=games).loc[keys].values; folds = np.zeros(ng, int)
    for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(ng), lab, pl)): folds[te] = f
    def feats(LP):
        R = LP.shape[1]; S = np.zeros((ng, R)); np.add.at(S, inv, LP); mean = S / cnt[:, None]; sq = np.zeros((ng, R)); np.add.at(sq, inv, LP ** 2); std = np.sqrt(np.maximum(sq / cnt[:, None] - mean ** 2, 0))
        return np.concatenate([mean, std, np.log(cnt)[:, None]], 1).astype(np.float32), S
    def cv(Xa):
        oof = np.zeros((ng, 10))
        for f in range(5):
            tr, te = folds != f, folds == f; ptr = np.unique(pl[tr]); inner = np.isin(pl, np.random.default_rng(f).choice(ptr, int(.15 * len(ptr)), replace=False))
            b = lgb.train(dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=15, min_data_in_leaf=40, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=1., verbose=-1, num_threads=8, seed=1),
                          lgb.Dataset(Xa[tr & ~inner], lab[tr & ~inner]), 3000, valid_sets=[lgb.Dataset(Xa[tr & inner], lab[tr & inner])], callbacks=[lgb.early_stopping(100, verbose=False)]); oof[te] = b.predict(Xa[te])
        return (oof.argmax(1) == lab).mean(), (np.abs(oof.argmax(1) - lab) <= 1).mean(), -np.log(oof[np.arange(ng), lab] + 1e-9).mean()
    res = {}
    for name, LP in (('base_11prof', LP0), ('cpol_10class', LP1)):
        X, S = feats(LP); acc, adj, ll = cv(X); raw = (S.argmax(1) == lab).mean() if LP.shape[1] == 10 else float('nan')
        res[name] = dict(acc=float(acc), adj=float(adj), ll=float(ll), raw_argmax_acc=float(raw)); print(f'{name:14s} single-game acc {acc:.4f}  within-1 {adj:.4f}  logloss {ll:.4f}  raw-likelihood argmax acc {raw:.4f}  ({time.time() - t0:.0f}s)', flush=True)
    X = np.concatenate([feats(LP0)[0], feats(LP1)[0][:, :-1]], 1); acc, adj, ll = cv(X); res['both'] = dict(acc=float(acc), adj=float(adj), ll=float(ll)); print(f'{"both":14s} single-game acc {acc:.4f}  within-1 {adj:.4f}  logloss {ll:.4f}', flush=True)
    d = res['cpol_10class']['acc'] - res['base_11prof']['acc']; res['decision'] = 'FULL SCALE' if d >= 0.01 else 'close E11'; print(f'cpol - base = {100 * d:+.2f} pt -> {res["decision"]}')
    json.dump(res, open(f'{out}/results_{a.name}.json', 'w'), indent=1); print('HSL_CPOL_PROBE_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['train', 'probe']); ap.add_argument('--name', default='hsl_cpol'); ap.add_argument('--steps', type=int, default=12500); ap.add_argument('--bs', type=int, default=192)
    ap.add_argument('--lr', type=float, default=2e-5); ap.add_argument('--wd', type=float, default=1e-4); ap.add_argument('--ema', type=float, default=0.999); ap.add_argument('--every', type=int, default=2500); ap.add_argument('--monitor', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--per-rank', type=int, default=600); ap.add_argument('--cap', type=int, default=40); a = ap.parse_args()
    if os.environ.get('GPU_FRAC'): torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_FRAC']))
    train(a) if a.mode == 'train' else probe(a)
