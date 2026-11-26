"""Does the human-SL net's metadata conditioning (source / time control / date) change how well its rank profiles separate our ranks?
(PLAN 2026-11-07; literature survey: KataGo's built-in rank_* profiles are hard-wired to KGS, byo-yomi 20 min + 5x30 s, 2020-03; our ranks
look Fox/Tygem-like inflated — D..6D ~ humanSL 6k..1d.) Same games as experiments/hsl_probe2.py (table A, 600 per rank, target side, <= 40
evenly spaced moves), the PyTorch checkpoint (src/hsl.py). For every metadata variant and each of the 11 production ranks: log p(played move);
per game the mean and std over the moves -> LightGBM 5-fold by player (single-game acc / within-1 / logloss), plus the model-free
"profile likelihood" estimate (softmax over ranks of the summed log p) and its Spearman correlation with the label.
  python experiments/hsl_meta_probe.py [--per-rank 600] [--cap 40] [--variants KGS,FOX,TYGEM,OGS,KGSFAST,KGS2024,KGSNOTC]"""
import sys, os, json, time, argparse, datetime
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import numpy as np, pandas as pd, torch, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import spearmanr
from hsl import build, INV_RANK
from hsl_data import build_many, unpack
from katago.game.board import Board
from katago.game.sgfmetadata import SGFMetadata
ap = argparse.ArgumentParser(); ap.add_argument('--per-rank', type=int, default=600); ap.add_argument('--cap', type=int, default=40); ap.add_argument('--variants', default='KGS,FOX,TYGEM,OGS,KGSFAST,KGS2024,KGSNOTC')
ap.add_argument('--out', default='data_proc/exp/hsl_meta'); ap.add_argument('--bs', type=int, default=768); a = ap.parse_args()
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.makedirs(a.out, exist_ok=True); t0 = time.time()
RANKS = ['15k', '8k', '6k', '4k', '3k', '2k', '1k', '1d', '3d', '5d', '7d']   # the production profiles
SRC = dict(KGS=SGFMetadata.SOURCE_KGS, FOX=SGFMetadata.SOURCE_FOX, TYGEM=SGFMetadata.SOURCE_TYGEM, OGS=SGFMetadata.SOURCE_OGS)


def meta(variant, rank, next_player):
    md = SGFMetadata(); md.bIsHuman = md.wIsHuman = True; md.gameRatednessIsUnknown = True; md.tcIsUnknown = False; md.tcIsByoYomi = True
    md.mainTimeSeconds = 1200; md.periodTimeSeconds = 30; md.byoYomiPeriods = 5; md.gameDate = datetime.date(2020, 3, 1); md.source = SGFMetadata.SOURCE_KGS
    if variant in SRC: md.source = SRC[variant]
    elif variant == 'KGSFAST': md.mainTimeSeconds = 60; md.periodTimeSeconds = 20; md.byoYomiPeriods = 3
    elif variant == 'KGS2024': md.gameDate = datetime.date(2024, 6, 1)
    elif variant == 'KGSNOTC': md.tcIsUnknown = True; md.tcIsByoYomi = False
    else: raise ValueError(variant)
    md.inverseBRank = md.inverseWRank = INV_RANK[rank]
    return md.get_metadata_row(next_player, 361).astype(np.float32)


T = pd.read_pickle('data_proc/kata_gamesA.pkl')
pick = pd.concat([g.sample(min(a.per_rank, len(g)), random_state=0) for _, g in T.groupby('label')]).sample(frac=1, random_state=1)
games = pick['key'].astype(int).values; y_all = pick['label'].astype(int).values; player_all = pick['player'].values; print(len(games), 'games', np.bincount(y_all).tolist(), flush=True)
pos_f = os.path.join(a.out, 'positions.npz')
if not os.path.exists(pos_f):
    B, G, A, MV, GI = [], [], [], [], []
    for g, b, gl, act, mover in build_many(games, a.cap, 'target', nproc=12):
        if len(act) == 0: continue
        B.append(b); G.append(gl); A.append(act); MV.append(mover); GI.append(np.full(len(act), g))
    np.savez(pos_f, B=np.concatenate(B), G=np.concatenate(G), A=np.concatenate(A), MV=np.concatenate(MV), GI=np.concatenate(GI)); print(f'positions built ({time.time() - t0:.0f}s)', flush=True)
z = np.load(pos_f); Bp, G, A, MV, GI = z['B'], z['G'], z['A'].astype(np.int64), z['MV'], z['GI']; N = len(A); print(N, 'positions', flush=True)
dev = torch.device('cuda'); model, cfg = build(dev)
Xg = torch.from_numpy(G).to(dev); Aa = torch.from_numpy(A).to(dev)
X16 = torch.empty((N, 22, 19, 19), dtype=torch.bfloat16, device=dev)
for k in range(0, N, 20000): X16[k:k + 20000] = torch.from_numpy(unpack(Bp[k:k + 20000])).to(dev).to(torch.bfloat16)
del Bp
rows_black = np.flatnonzero(MV == 0); rows_white = np.flatnonzero(MV == 1)


@torch.no_grad()
def logp(mrow_b, mrow_w):
    out = torch.empty(N, device=dev); Mb = torch.from_numpy(mrow_b).to(dev); Mw = torch.from_numpy(mrow_w).to(dev)
    for rows, M in ((rows_black, Mb), (rows_white, Mw)):
        for k in range(0, len(rows), a.bs):
            ii = torch.from_numpy(rows[k:k + a.bs]).to(dev)
            with torch.autocast('cuda', dtype=torch.bfloat16): o = model(X16[ii], Xg[ii], input_meta=M.expand(len(ii), -1))
            pol = o[0][0].float()[:, 0, :]; out[ii] = torch.log_softmax(pol, 1)[torch.arange(len(ii), device=dev), Aa[ii]]
    return out.cpu().numpy()


keys, inv = np.unique(GI, return_inverse=True); ng = len(keys); cnt = np.bincount(inv, minlength=ng).astype(np.float32)
lab = pd.Series(y_all, index=games).loc[keys].values; pl = pd.Series(player_all, index=games).loc[keys].values
folds = np.zeros(ng, int)
for f, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(ng), lab, pl)): folds[te] = f


def cv(Xa):
    oof = np.zeros((ng, 10))
    for f in range(5):
        tr, te = folds != f, folds == f; ptr = np.unique(pl[tr]); inner = np.isin(pl, np.random.default_rng(f).choice(ptr, int(.15 * len(ptr)), replace=False))
        b = lgb.train(dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=15, min_data_in_leaf=40, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=1., verbose=-1, num_threads=12, seed=1),
                      lgb.Dataset(Xa[tr & ~inner], lab[tr & ~inner]), 3000, valid_sets=[lgb.Dataset(Xa[tr & inner], lab[tr & inner])], callbacks=[lgb.early_stopping(100, verbose=False)]); oof[te] = b.predict(Xa[te])
    return (oof.argmax(1) == lab).mean(), (np.abs(oof.argmax(1) - lab) <= 1).mean(), -np.log(oof[np.arange(ng), lab] + 1e-9).mean()


res = {}
for v in a.variants.split(','):
    f_ = os.path.join(a.out, f'lp_{v}.npy')
    if os.path.exists(f_): LP = np.load(f_)
    else:
        LP = np.stack([logp(meta(v, r, Board.BLACK), meta(v, r, Board.WHITE)) for r in RANKS], 1); np.save(f_, LP); print(f'  {v}: log p for {len(RANKS)} ranks ({time.time() - t0:.0f}s)', flush=True)
    S = np.zeros((ng, len(RANKS))); np.add.at(S, inv, LP); mean = S / cnt[:, None]; sq = np.zeros((ng, len(RANKS))); np.add.at(sq, inv, LP ** 2); std = np.sqrt(np.maximum(sq / cnt[:, None] - mean ** 2, 0))
    lr = S - S.max(1, keepdims=True); post = np.exp(lr); post /= post.sum(1, keepdims=True); erank = post @ np.arange(len(RANKS)); sharp = (S.max(1) - S.mean(1)) / cnt
    acc, adj, ll = cv(np.concatenate([mean, std, np.log(cnt)[:, None]], 1).astype(np.float32))
    res[v] = dict(acc=acc, adj=adj, ll=ll, rho=spearmanr(erank, lab)[0], sharp=sharp.mean(), lp=mean.max(1).mean())
    print(f'{v:8s} LightGBM on 11-profile mean/std: single-game acc {acc:.4f}  within-1 {adj:.4f}  logloss {ll:.4f} | profile-likelihood expected rank: Spearman {res[v]["rho"]:.4f}, sharpness (max-mean log-lik per move) {sharp.mean():.4f}, best-profile mean log p {mean.max(1).mean():.4f}  ({time.time() - t0:.0f}s)', flush=True)
json.dump(res, open(os.path.join(a.out, 'results.json'), 'w'), indent=1); print('HSL_META_DONE')
