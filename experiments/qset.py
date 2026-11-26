"""Question-level set model (token = one game): a small Transformer / attention-pooling network over the per-game outputs of the production
pipeline (evidence of the full stacker and of the opponent stacker, human-SL curves of both sides, a few per-game scalars), trained on
simulated questions drawn on the fly from the out-of-fold per-game outputs, fold-crossed over players like the question GBM.
Compared, on the evaluation questions of c1_cv.py / blend_cv.py (old games, players >= 9 games), with the production question GBM
(qfeat version 2) trained on the same tables, and with the mean of both.
  python experiments/qset.py SEED [--tag C3] [--d 96] [--layers 2] [--steps 4000] [--seeds 3] [--nset testlike|uniform] [--device cuda]"""
import sys, json, os, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, lightgbm as lgb, torch, torch.nn as nn
from common import NUM_CLASSES, decide
from stack_cv import pool_arrays
from qfeat import arrays, question
from agg_compare import scores, macro
ap = argparse.ArgumentParser(); ap.add_argument('seed', type=int); ap.add_argument('--tag', default='C3'); ap.add_argument('--d', type=int, default=96); ap.add_argument('--layers', type=int, default=2)
ap.add_argument('--steps', type=int, default=4000); ap.add_argument('--seeds', type=int, default=3); ap.add_argument('--nset', default='uniform'); ap.add_argument('--device', default='cuda'); ap.add_argument('--drop', type=float, default=.1)
ap.add_argument('--bs', type=int, default=512); ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--wd', type=float, default=.05); ap.add_argument('--no-opp', action='store_true'); ap.add_argument('--smooth', type=float, default=0.); ap.add_argument('--every', type=int, default=250); ap.add_argument('--noise', type=float, default=0.); ap.add_argument('--name', default=''); ap.add_argument('--arm', default='', help='pipeline of blend3_cv.py (new, new1, c1, fixed, old): GBM probabilities from its cache, set-model probabilities saved next to them')
a = ap.parse_args(); seed = a.seed; TAG = a.tag; dev = a.device; torch.set_num_threads(4)
OLD = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']; EXT = {'C1': ['C1'], 'C2': ['C1', 'C2'], 'C3': ['C1', 'C2', 'C3'], 'D1': ['C1', 'C2', 'C3', 'D1'], 'D2': ['C1', 'C2', 'C3', 'D1', 'D2']}
tabs = OLD + [f'data_proc/kata_games{x}.pkl' for x in EXT[TAG]]; cv, ch = f'runs/cv_AB{TAG}d0_v5', f'runs/cv_AB{TAG}o0'
NEW = OLD + [f'data_proc/kata_gamesC{i}.pkl' for i in (1, 2, 3)]; ARMS = {'old': ('runs/cv_ABa0_v5', 'runs/cv_ABo0', OLD), 'new': ('runs/cv_ABC3d0_v5', 'runs/cv_ABC3o0', NEW), 'fixed': ('runs/cv_ABf_v5', 'runs/cv_ABfo0', ['data_proc/kata_gamesF.pkl']), 'new1': ('runs/cv_ABC3d1_v5', 'runs/cv_ABC3o1', NEW), 'c1': ('runs/cv_ABC1d0_v5', 'runs/cv_ABC1o0', OLD + ['data_proc/kata_gamesC1.pkl'])}
if a.arm: cv, ch, tabs = ARMS[a.arm]; TAG = a.arm
z0 = np.load('runs/cv_ABa0_v5/oof.npz'); y0, player0, key0, fold0 = z0['label'].astype(int), z0['player'], z0['key'].astype(int), z0['fold']
by0 = {int(p): g.values for p, g in pd.Series(np.arange(len(y0))).groupby(player0)}; rng = np.random.default_rng(seed); Q = []
for p, ii in by0.items():
    if len(ii) < 9: continue
    for _ in range(3):
        n = int(rng.integers(5, min(20, len(ii)) + 1)); Q.append((p, rng.choice(ii, n, replace=False)))
qy = np.array([y0[i[0]] for _, i in Q]); qf = np.array([fold0[i[0]] for _, i in Q]); qp = np.array([p for p, _ in Q]); qn = np.array([len(i) for _, i in Q]); qk = [key0[i] for _, i in Q]
def ev_of(c):
    z = np.load(c + '/oof.npz'); M = json.load(open(c + '/meta.json')); pri = np.array([M['fold_priors'][str(k)] for k in range(5)]); return z, np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']])
z, ev = ev_of(cv); zc, evo = ev_of(ch); key = z['key'].astype(int); assert (zc['key'] == z['key']).all(); y, player, fold = z['label'].astype(int), z['player'], z['fold']
T = pd.concat([pd.read_pickle(t) for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index(); G = pool_arrays(T); A = arrays(T, z['probs']); pos = pd.Series(np.arange(len(key)), index=key)
QI = [pos.loc[k].values for k in qk]; by = {int(p): g.values for p, g in pd.Series(np.arange(len(y))).groupby(player)}; pls = np.array(sorted(by)); pfold = {p: int(fold[by[p][0]]) for p in pls}; py = {p: int(y[by[p][0]]) for p in pls}
print(f'{TAG}: {len(key)} games, {len(pls)} players, {len(Q)} evaluation questions', flush=True)

# ---- production question GBM on the same tables (cached)
gp = f'data_proc/exp/qprob3/{a.arm}_q{seed}.npy' if a.arm else f'data_proc/exp/qset_gbm_{TAG}_s{seed}.npy'
if os.path.exists(gp): pg = np.load(gp)
else:
    f = lambda ii: question(ev, G, ii, evo, A, True); QF = np.stack([f(i) for i in QI]); r = np.random.default_rng(seed + 1000); TR = []
    for p, ii in by.items():
        for _ in range(6): TR.append((p, r.choice(ii, int(r.integers(1, len(ii) + 1)), replace=False)))
    F = np.stack([f(i) for _, i in TR]); Ty = np.array([y[i[0]] for _, i in TR]); Tp = np.array([p for p, _ in TR]); Tf = np.array([fold[i[0]] for _, i in TR]); pg = np.zeros((len(Q), NUM_CLASSES))
    for fd in range(5):
        m = qf == fd
        for s in range(5):
            inner = np.random.default_rng(100 * fd + s + 1).choice(pls, int(.15 * len(pls)), replace=False); isin = np.isin(Tp, inner); tr = (Tf != fd) & ~isin; va = (Tf != fd) & isin
            bst = lgb.train(dict(objective='multiclass', num_class=NUM_CLASSES, learning_rate=.05, num_leaves=15, min_data_in_leaf=60, feature_fraction=.8, bagging_fraction=.8, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=s + 1), lgb.Dataset(F[tr], Ty[tr]), 2000, valid_sets=[lgb.Dataset(F[va], Ty[va])], callbacks=[lgb.early_stopping(100, verbose=False)]); pg[m] += bst.predict(QF[m]) / 5
    np.save(gp, pg)
print(f'question GBM: micro {scores(decide(pg), qy).mean():.4f}', flush=True)

# ---- per-game token features
cols = [ev] + ([] if a.no_opp else [evo]) + [G['LT'], G['LO']] + [np.stack([G['LL'], G['BIG'], G['hds'], G['hd'], A['WR'], A['TP'], A['OP'], A['TP'] - A['OP'], A['NM'] / 100., A['DLL'], A['DLP'], A['OLL'], A['COL'], A['EX']], 1)]
X = np.concatenate(cols, 1).astype(np.float32); X = np.clip((X - X.mean(0)) / (X.std(0) + 1e-6), -6, 6); Xt = torch.tensor(X, device=dev); D = X.shape[1]; print(f'{D} per-game features', flush=True)

class QSet(nn.Module):
    def __init__(s, d_in, d, layers, drop):
        super().__init__(); s.inp = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, drop, batch_first=True, norm_first=True), layers, enable_nested_tensor=False) if layers else None
        s.att = nn.Linear(d, 1); s.head = nn.Sequential(nn.Linear(3 * d + 2, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, NUM_CLASSES))
    def forward(s, x, mask):
        h = s.inp(x); h = s.enc(h, src_key_padding_mask=~mask) if s.enc is not None else h; m = mask.unsqueeze(-1).float(); n = m.sum(1); mean = (h * m).sum(1) / n
        w = s.att(h).masked_fill(~mask.unsqueeze(-1), -1e9).softmax(1); return s.head(torch.cat([mean, (h * w).sum(1), mean * n / 10., torch.log(n), n / 20.], -1))

def batch(qs):
    """qs: list of game-row index arrays -> padded tensors."""
    L = max(len(i) for i in qs); idx = np.zeros((len(qs), L), np.int64); mk = np.zeros((len(qs), L), bool)
    for j, i in enumerate(qs): idx[j, :len(i)] = i; mk[j, :len(i)] = True
    return Xt[torch.tensor(idx, device=dev)], torch.tensor(mk, device=dev)
def draw(r, p):
    ii = by[p]; n = int(r.choice([5, 10, 15, 20])) if a.nset == 'testlike' else int(r.integers(1, 21)); n = min(n, len(ii)); return r.choice(ii, n, replace=False)
@torch.no_grad()
def predict(model, qs):
    model.eval(); out = []
    for k in range(0, len(qs), 2048): x, m = batch(qs[k:k + 2048]); out.append(model(x, m).float().softmax(-1).cpu().numpy())
    return np.concatenate(out)
SM = None
if a.smooth > 0:  # soft targets: a.smooth of the mass on the adjacent classes (the metric gives e^-1 for an adjacent answer)
    SM = np.eye(NUM_CLASSES) * (1 - a.smooth)
    for c in range(NUM_CLASSES):
        nb = [k for k in (c - 1, c + 1) if 0 <= k < NUM_CLASSES]
        for k in nb: SM[c, k] = a.smooth / len(nb)
    SM = torch.tensor(SM, dtype=torch.float32, device=dev)
ps = np.zeros((len(Q), NUM_CLASSES)); t0 = time.time()
for fd in range(5):
    m = np.flatnonzero(qf == fd); qs_eval = [QI[j] for j in m]; cand = np.array([p for p in pls if pfold[p] != fd])
    for s in range(a.seeds):
        r = np.random.default_rng(1000 * seed + 100 * fd + s + 1); inner = set(r.choice(cand, int(.15 * len(cand)), replace=False).tolist()); trp = np.array([p for p in cand if p not in inner]); inn = sorted(inner)
        rv = np.random.default_rng(7); VQ = [draw(rv, p) for p in inn for _ in range(6)]; Vy = np.array([py[p] for p in inn for _ in range(6)])
        torch.manual_seed(1000 * seed + 100 * fd + s); model = QSet(D, a.d, a.layers, a.drop).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=.05); best = (9., None, 0)
        for step in range(1, a.steps + 1):
            model.train(); pp = r.choice(trp, a.bs); x, mk = batch([draw(r, p) for p in pp]); x = x + a.noise * torch.randn_like(x) if a.noise else x; yy = torch.tensor([py[p] for p in pp], device=dev); lo = model(x, mk)
            loss = nn.functional.cross_entropy(lo, yy) if SM is None else -(SM[yy] * lo.log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step()
            if step % a.every == 0:
                pv = predict(model, VQ); ll = -np.log(pv[np.arange(len(Vy)), Vy] + 1e-9).mean()
                if ll < best[0]: best = (ll, {k: v.clone() for k, v in model.state_dict().items()}, step)
        model.load_state_dict(best[1]); pe = predict(model, qs_eval); ps[m] += pe / a.seeds
        print(f'  fold {fd} seed {s}: best inner logloss {best[0]:.4f} at step {best[2]}; eval micro {scores(decide(pe), qy[m]).mean():.4f} (GBM {scores(decide(pg[m]), qy[m]).mean():.4f})  {time.time() - t0:.0f}s', flush=True)
np.save(f'data_proc/exp/qprob3/qs{a.name}_{a.arm}_q{seed}.npy' if a.arm else f'data_proc/exp/qset_{TAG}_s{seed}_{a.name or "base"}.npy', ps)
R = {'question GBM': pg, 'set model': ps, 'mean of both': (pg + ps) / 2, 'geometric mean': np.exp((np.log(pg + 1e-9) + np.log(ps + 1e-9)) / 2)}; R['geometric mean'] /= R['geometric mean'].sum(1, keepdims=True)
S = {k: scores(decide(v), qy) for k, v in R.items()}; L = {k: -np.log(v[np.arange(len(qy)), qy] + 1e-9) for k, v in R.items()}; pp = np.unique(qp); idx = {p: np.flatnonzero(qp == p) for p in pp}; r = np.random.default_rng(0); B = [np.concatenate([idx[p] for p in r.choice(pp, len(pp))]) for _ in range(2000)]
def boot(u, v, Z):
    o = [Z[u][ii].mean() - Z[v][ii].mean() for ii in B]; return f'{np.mean(o):+.4f} [{np.percentile(o, 2.5):+.4f}, {np.percentile(o, 97.5):+.4f}]'
for k in R: print(f'{k:15s} micro {S[k].mean():.4f} macro {macro(S[k], qy):.4f} logloss {L[k].mean():.4f} | n<=7 {S[k][qn <= 7].mean():.3f} n 8-11 {S[k][(qn > 7) & (qn <= 11)].mean():.3f} n>=12 {S[k][qn >= 12].mean():.3f}' + ('' if k == 'question GBM' else f' | - GBM: score {boot(k, "question GBM", S)} logloss {boot(k, "question GBM", L)}'), flush=True)
