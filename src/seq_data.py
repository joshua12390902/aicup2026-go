"""Per-move KataGo outputs of the analysed games as token sequences for the move-sequence Transformer (src/seq_train.py).
One token per move (both sides): side flag, move index, main-net and human-profile statistics of the played move, the mover's value before the
move and the loss the move caused. The human-profile columns keep the order of the extraction (rank_15k .. rank_7d, 11 profiles, one pass).
  AICUP_PROC=... python src/seq_data.py --dirs data_proc/kataA data_proc/kataB_val data_proc/kataB_tr --out data_proc/seq/AB.npz
  python src/seq_data.py --dirs data_proc/test_feats/kata1 --out data_proc/test_feats/seq.npz      # test games: keys question_id#k, label -1
Output npz: tok [N, NF] float16 (all games concatenated), ptr [G+1], key, label, player, glob [G, NG] float32, names of the token features."""
import argparse, glob, os, pickle, sys, time
import numpy as np
from multiprocessing import Pool
NP = 11
NAMES = ['side', 't', 'lp_main', 'lrank_main', 'ent_main', 'top1_main', 'score_std', 'wr', 'lead', 'wl', 'll', 'last'] + [f'{c}_{j}' for c in ('lh', 'eh', 't1h', 'lrh') for j in range(NP)]
NF = len(NAMES); NG = 5


def game_tokens(g):
    T = len(g['p_main']); col = g['color']; hd = int(g.get('hd', 0))
    if isinstance(col, str): col = 1 if col.strip().upper().startswith('W') else 0
    first = 1 if hd >= 2 else 0; X = np.zeros((T, NF), np.float32); t = np.arange(T)
    wr = np.nan_to_num(g['winrate'].astype(np.float32), nan=0.5); ld = np.nan_to_num(g['lead'].astype(np.float32))
    wl = np.zeros(T, np.float32); ll = np.zeros(T, np.float32); wl[:-1] = wr[:-1] - (1 - wr[1:]); ll[:-1] = ld[:-1] + ld[1:]  # as stack_features.game_row
    X[:, 0] = ((t + col + first) & 1) == 0  # 1 = the target player's move (target indices start at (col + first) & 1)
    X[:, 1] = t / 200.0; X[:, 2] = np.log(np.clip(g['p_main'], 1e-6, 1)) / 4.0; X[:, 3] = np.log1p(np.maximum(g['rank_main'].astype(np.float32), 0)) / 3.0
    X[:, 4] = np.nan_to_num(g['ent_main']) / 3.0; X[:, 5] = np.nan_to_num(g['top1_main']); X[:, 6] = np.clip(np.nan_to_num(g['score_std']) / 10.0, 0, 4)
    X[:, 7] = wr; X[:, 8] = np.clip(ld / 15.0, -4, 4); X[:, 9] = np.clip(wl, -1, 1); X[:, 10] = np.clip(ll / 5.0, -4, 8); X[T - 1, 11] = 1.0
    ph = g['p_human']; assert ph.shape[1] == NP, ph.shape
    X[:, 12:12 + NP] = np.log(np.clip(ph, 1e-6, 1)) / 4.0; X[:, 12 + NP:12 + 2 * NP] = np.nan_to_num(g['ent_human']) / 3.0
    X[:, 12 + 2 * NP:12 + 3 * NP] = np.nan_to_num(g['top1_human']); X[:, 12 + 3 * NP:12 + 4 * NP] = np.log1p(np.maximum(g['rank_human'].astype(np.float32), 0)) / 3.0
    glob = np.array([col, (hd if col == 0 else -hd) / 9.0 if hd >= 2 else 0.0, float(hd == 1), float(hd >= 2), T / 300.0], np.float32)
    return X.astype(np.float16), glob


def _shard(fp):
    out = []
    for g in pickle.load(open(fp, 'rb')):
        if len(g['p_main']) < 2: continue
        X, gl = game_tokens(g); out.append((g['key'], int(g.get('label', -1)), int(g.get('player', -1)), X, gl))
    return out


def build(dirs, nproc=10):
    files = [fp for d in dirs for fp in sorted(glob.glob(os.path.join(d, '*.pkl')))]; R = {}
    with Pool(nproc) as pool:
        for out in pool.imap(_shard, files):
            for k, y, p, X, gl in out: R[k] = (y, p, X, gl)  # a later dir replaces the same key
    keys = sorted(R, key=lambda k: (str(type(k)), k)); lens = np.array([len(R[k][2]) for k in keys]); ptr = np.zeros(len(keys) + 1, np.int64); ptr[1:] = np.cumsum(lens)
    tok = np.concatenate([R[k][2] for k in keys]); G = np.stack([R[k][3] for k in keys])
    return dict(tok=tok, ptr=ptr, key=np.array(keys), label=np.array([R[k][0] for k in keys], np.int16), player=np.array([R[k][1] for k in keys], np.int64), glob=G, names=np.array(NAMES))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dirs', nargs='+', required=True); ap.add_argument('--out', required=True); ap.add_argument('--nproc', type=int, default=10); a = ap.parse_args()
    t0 = time.time(); D = build(a.dirs, a.nproc); np.savez(a.out, **D)
    L = np.diff(D['ptr']); print(f'wrote {a.out}: {len(D["key"])} games, {len(D["tok"])} tokens x {NF} features, moves per game mean {L.mean():.0f} p99 {np.percentile(L, 99):.0f} max {L.max()}, {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
