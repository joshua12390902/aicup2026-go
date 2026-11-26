"""Per-game mean CNN logits for a list of packed game indices (for stacking).
Usage: python src/cnn_game_logits.py --ckpt runs/v4_libs_ema/best.pt --games data_proc/kata_games.pkl --out data_proc/cnn_logits_v4.npz"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from data import Packed, query_planes
from predict import load, uses_opp
_pk = None


def _planes(args):
    global _pk
    if _pk is None: _pk = Packed()
    g, cap, opp, libs = args
    X, _ = query_planes(_pk, [g], cap, use_opp=opp, libs=libs)
    return X


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--games', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--cap', type=int, default=48); ap.add_argument('--nproc', type=int, default=8); ap.add_argument('--chunk', type=int, default=256)
    ap.add_argument('--by-side', action='store_true', help='also save the mean logits over the target\'s moves (logits_t) and over the opponent\'s moves (logits_o); needs --cap 0 and a checkpoint trained with --use-opp')
    a = ap.parse_args(); dev = torch.device('cuda')
    df = pd.read_pickle(a.games); games = [int(k) for k in df['key']]
    opp, libs = uses_opp(a.ckpt); net = load(a.ckpt, dev)
    out = np.zeros((len(games), 10), np.float32); t0 = time.time(); pk = Packed() if a.by_side else None; out_t = np.zeros((len(games), 10), np.float32); out_o = np.zeros((len(games), 10), np.float32)
    if a.by_side: assert a.cap == 0 and opp, '--by-side needs --cap 0 and an opponent-aware checkpoint'
    with Pool(a.nproc) as pool:
        for i in range(0, len(games), a.chunk):
            chunk = games[i:i + a.chunk]
            Xs = pool.map(_planes, [(g, a.cap, opp, libs) for g in chunk])
            X = np.concatenate(Xs); lens = [len(x) for x in Xs]
            L = []
            with torch.no_grad():
                for j in range(0, len(X), 2048):
                    xb = torch.from_numpy(X[j:j + 2048]).to(dev).float().contiguous(memory_format=torch.channels_last)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        L.append(net(xb).float().cpu())
            L = torch.cat(L).numpy(); off = 0
            for k, n in enumerate(lens):
                out[i + k] = L[off:off + n].mean(0)
                if a.by_side:  # positions are all moves in order; the target's are those of parity (colour + first)
                    g = chunk[k]; assert n == int(pk.n_moves[g]), (n, int(pk.n_moves[g])); mt = ((np.arange(n) - ((int(pk.color[g]) + int(pk.first[g])) & 1)) % 2) == 0; Lg = L[off:off + n]
                    out_t[i + k] = Lg[mt].mean(0) if mt.any() else 0; out_o[i + k] = Lg[~mt].mean(0) if (~mt).any() else 0
                off += n
            if (i // a.chunk) % 10 == 0:
                print(f'{i + len(chunk)}/{len(games)}  {time.time() - t0:.0f}s', flush=True)
    if a.by_side: np.savez(a.out, key=np.asarray(games), logits=out, logits_t=out_t, logits_o=out_o)
    else: np.savez(a.out, key=np.asarray(games), logits=out)
    print('saved', a.out)


if __name__ == '__main__':
    main()
