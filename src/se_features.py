"""Per-move outputs of the released Strength Estimator network (src/se_net.py) for packed or test games, and per-game feature rows.
  python src/se_features.py --keys data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl --out data_proc/se_infty
  python src/se_features.py --test tests/x.csv --out data_proc/test_feats/se
Output: shards <out>/se_*.pkl of {key, beta[T], lp[T], rank[T], value[T+1]}, index = move index:
beta[t] scores move t (network input = board after move t, the mover is the side NOT to move, as in the authors' getFeatures),
lp[t]/rank[t] = policy log-prob / rank of move t from the board before it. value[t] = value of the board before move t for its side to move."""
import argparse, glob, os, pickle, sys, threading, time
from multiprocessing import Pool
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import replay_captures, setup_first, parse_moves, parse_handicap, NPTS, BOARD
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
_PK = None


def se_planes(mv, cm, cp, setup, first):
    """uint8 [T+1, 18, 19, 19]: position t = board after t moves, side to move = mover of move t."""
    T = len(mv); b = np.zeros(NPTS, np.uint8)
    if len(setup): b[np.asarray(setup, int)] = 1
    B = np.zeros((T + 1, NPTS), np.uint8); B[0] = b; j = 0
    for i, p in enumerate(mv):
        b[int(p)] = 1 + ((i + first) & 1)
        while j < len(cm) and cm[j] == i: b[int(cp[j])] = 0; j += 1
        B[i + 1] = b
    B = B.reshape(T + 1, BOARD, BOARD); X = np.zeros((T + 1, 18, BOARD, BOARD), np.uint8); s = 1 + ((np.arange(T + 1) + first) & 1)
    for k in range(8):
        H = B[np.maximum(np.arange(T + 1) - k, 0)]; valid = (np.arange(T + 1) - k >= 0)[:, None, None]; ss = s[:, None, None]
        X[:, 2 * k] = (H == ss) & valid; X[:, 2 * k + 1] = (H == 3 - ss) & valid
    X[:, 16] = (s == 1)[:, None, None]; X[:, 17] = (s == 2)[:, None, None]
    return X


def se_row(g, col, first):
    """Per-game features from one shard entry; col 0 black / 1 white, first 1 if move 0 was White's."""
    b, lp, r, v = g['beta'], g['lp'], g['rank'].astype(np.float32), g['value']; T = len(b); f = {}
    tgt = np.arange((col + first) & 1, T, 2); opp = np.arange(1 - ((col + first) & 1), T, 2); vl = v[:-1] + v[1:]  # value lost by the mover of each move (values are from the side to move)
    for pre, idx in (('se_t_', tgt), ('se_o_', opp)):
        if len(idx) == 0: continue
        x = b[idx]; f[pre + 'mean'] = x.mean(); f[pre + 'std'] = x.std(); f[pre + 'q10'] = np.quantile(x, .1); f[pre + 'q50'] = np.median(x); f[pre + 'q90'] = np.quantile(x, .9)
        for name, lo, hi in (('open', 0, 60), ('mid', 60, 160), ('end', 160, 10 ** 9)):
            m = (idx >= lo) & (idx < hi)
            if m.any(): f[pre + name] = x[m].mean()
        f[pre + 'lp'] = lp[idx].mean(); f[pre + 'top1'] = (r[idx] == 0).mean(); f[pre + 'top3'] = (r[idx] < 3).mean(); f[pre + 'lrank'] = np.log1p(r[idx]).mean(); f[pre + 'vloss'] = vl[idx].mean()
    if 'se_t_mean' in f and 'se_o_mean' in f: f['se_d_mean'] = f['se_t_mean'] - f['se_o_mean']; f['se_d_lp'] = f['se_t_lp'] - f['se_o_lp']
    return f


def load_shards(d):
    out = {}
    for fp in sorted(glob.glob(os.path.join(d, 'se_*.pkl'))):
        for g in pickle.load(open(fp, 'rb')): out[g['key']] = g
    return out


def add_se(df, shards, prefix=''):
    """Add se_* columns to a per-game table (columns key, color, hd). Games without SE output get NaN."""
    rows = []
    for k, c, h in zip(df['key'], df['color'], df['hd']):
        g = shards.get(k if isinstance(k, str) else int(k))
        rows.append(se_row(g, int(c), 1 if int(h) >= 2 else 0) if g is not None else {})
    x = pd.DataFrame(rows, index=df.index)
    if prefix: x.columns = [c.replace('se_', prefix + '_', 1) for c in x.columns]
    return pd.concat([df, x], axis=1)


def _init():
    global _PK
    from data import Packed
    _PK = Packed()


def _train_item(k):
    mv, cm, cp, col, setup, first = _PK.game_ext(k)
    return k, np.asarray(mv, np.int16), se_planes(mv, cm, cp, setup, first)


def _test_item(it):
    key, sgf = it; mv = parse_moves(sgf); hd = parse_handicap(sgf); setup, first = setup_first(hd); caps = replay_captures(mv, setup, first)
    cm = [c[0] for c in caps]; cp = [c[1] for c in caps]
    return key, np.asarray(mv, np.int16), se_planes(mv, cm, cp, setup, first)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--keys', nargs='*', default=[]); ap.add_argument('--test', nargs='*', default=[]); ap.add_argument('--out', required=True)
    ap.add_argument('--model', default=os.path.join(ROOT, 'external', 'se_go', 'se_infty_go.pt')); ap.add_argument('--batch', type=int, default=1024); ap.add_argument('--limit', type=int, default=0); ap.add_argument('--workers', type=int, default=6); ap.add_argument('--shard', type=int, default=2000)
    a = ap.parse_args()
    from se_net import SENet
    os.makedirs(a.out, exist_ok=True); done = set()
    for f in glob.glob(os.path.join(a.out, 'se_*.pkl')): done.update(d['key'] for d in pickle.load(open(f, 'rb')))
    if a.test:
        items = []
        for path in a.test:
            df = pd.read_csv(path)
            for _, r in df.iterrows():
                for k in range(1, int(r['num_games']) + 1):
                    s = r.get(f'sgf_{k}')
                    if isinstance(s, str) and s.strip() and f"{r['question_id']}#{k}" not in done: items.append((f"{r['question_id']}#{k}", s))
        items = items[:a.limit] if a.limit else items; fn = _test_item; pool = Pool(a.workers)
    else:
        keys = pd.concat([pd.read_pickle(t)[['key']] for t in a.keys])['key'].astype(int).drop_duplicates().tolist(); items = [k for k in keys if k not in done]
        items = items[:a.limit] if a.limit else items; fn = _train_item; pool = Pool(a.workers, initializer=_init)
    dev = 'cuda'; net = SENet(a.model).to(dev).eval(); print(f'{len(items)} games to do ({len(done)} done), model {os.path.basename(a.model)}', flush=True)
    t0 = time.time(); n = np_ = 0; shard = []; sid = len(glob.glob(os.path.join(a.out, 'se_*.pkl'))); buf = []; bufn = 0; parts = {}
    def run(buf):
        X = torch.from_numpy(np.concatenate([x for _, _, x in buf])).to(dev, non_blocking=True).float()
        with torch.inference_mode(), torch.autocast('cuda', dtype=torch.float16):
            s, p, v = net(X); p = p.float(); lp = torch.log_softmax(p, 1)
        M = torch.cat([torch.from_numpy(np.r_[m.astype(np.int64), 361]) for _, m, _ in buf]).to(dev)  # move played from each position; 361 (pass) after the last move, ignored
        a_ = lp.gather(1, M[:, None])[:, 0]; r = (p > p.gather(1, M[:, None])).sum(1)
        s, a_, r, v = s.float().cpu().numpy(), a_.cpu().numpy(), r.cpu().numpy(), v.float().cpu().numpy(); out = []; o = 0
        for key, m, x in buf:
            L = len(x); out.append({'key': key, 'beta': s[o + 1:o + L].astype(np.float32), 'lp': a_[o:o + L - 1].astype(np.float32), 'rank': r[o:o + L - 1].astype(np.int16), 'value': v[o:o + L].astype(np.float32)}); o += L
        return out
    def flush():
        nonlocal shard, sid
        if shard: pickle.dump(shard, open(os.path.join(a.out, f'se_{sid:04d}.pkl'), 'wb')); sid += 1; shard = []
    # Pool.imap does not throttle: planes are made about 25x faster than the GPU eats them (1.5 MB/game), which filled the 120 GiB memory limit twice on 2026-11-03
    room = threading.BoundedSemaphore(a.workers * 6)
    def feed():
        for x in items:
            room.acquire(); yield x
    for it in pool.imap(fn, feed(), chunksize=1):
        room.release(); buf.append(it); bufn += len(it[2])
        if bufn >= a.batch:
            for r in run(buf): shard.append(r); n += 1; np_ += len(r['beta']) + 1
            buf = []; bufn = 0
            if len(shard) >= a.shard: flush()
            if n // 200 > (n - 1) // 200 or n % 200 < 8: print(f'{n}/{len(items)} games  {np_ / (time.time() - t0):.0f} pos/s  {(time.time() - t0) / 60:.1f} min', flush=True)
    if buf:
        for r in run(buf): shard.append(r); n += 1; np_ += len(r['beta']) + 1
    flush(); pool.close(); print(f'{n}/{len(items)} games  {np_ / (time.time() - t0):.0f} pos/s  {(time.time() - t0) / 60:.1f} min  SE_DONE', flush=True)


if __name__ == '__main__':
    main()
