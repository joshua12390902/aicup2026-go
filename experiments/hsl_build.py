"""Build KataGo-format inputs for fine-tuning the human-SL network on rank labels: per rank N training games (train players) and M validation
games (val players), the target player's moves (at most --cap evenly spaced), bit-packed. Shards data_proc/hsl/{train,val}_XXXX.npz with
bin [P,22,46] uint8, glob [P,19] f32, act [P] i16, gptr [G+1] i64, label [G] i8, player [G] i32, game [G] i64. Resumable (skips existing shards).
  AICUP_PROC=... python experiments/hsl_build.py --per-rank 4000 --val-per-rank 300 --cap 60 --nproc 12"""
import sys, os, time, argparse
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import numpy as np
from data import Packed
from hsl_data import build_many
ap = argparse.ArgumentParser(); ap.add_argument('--per-rank', type=int, default=4000); ap.add_argument('--val-per-rank', type=int, default=300); ap.add_argument('--cap', type=int, default=60)
ap.add_argument('--nproc', type=int, default=12); ap.add_argument('--shard', type=int, default=2000); ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data_proc/hsl')); ap.add_argument('--seed', type=int, default=0); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); pk = Packed(); split = np.load(os.path.join(os.environ['AICUP_PROC'], 'split.npz')); rng = np.random.default_rng(a.seed)
vp = set(split['val_players'].tolist()); is_val = np.isin(pk.player, list(vp)); label = pk.label.astype(int)
def sample(mask, n):
    out = []
    for k in range(10):
        idx = np.flatnonzero(mask & (label == k)); out.append(rng.choice(idx, min(n, len(idx)), replace=False))
    out = np.concatenate(out); rng.shuffle(out); return out
sets = {'train': sample(~is_val, a.per_rank), 'val': sample(is_val, a.val_per_rank)}
for name, games in sets.items():
    print(name, len(games), 'games, ranks', np.bincount(label[games], minlength=10).tolist(), flush=True)
    for si in range(0, len(games), a.shard):
        f = os.path.join(a.out, f'{name}_{si // a.shard:04d}.npz')
        if os.path.exists(f): continue
        t0 = time.time(); B, G, A, ptr, lab, pl, gid = [], [], [], [0], [], [], []
        for g, b, gl, act, mover in build_many(games[si:si + a.shard], a.cap, 'target', nproc=a.nproc):
            if len(act) == 0: continue
            B.append(b); G.append(gl); A.append(act); ptr.append(ptr[-1] + len(act)); lab.append(label[g]); pl.append(pk.player[g]); gid.append(g)
        np.savez(f, bin=np.concatenate(B), glob=np.concatenate(G), act=np.concatenate(A), gptr=np.asarray(ptr, np.int64), label=np.asarray(lab, np.int8), player=np.asarray(pl, np.int32), game=np.asarray(gid, np.int64))
        print(f'  {f}: {len(gid)} games, {ptr[-1]} positions, {time.time() - t0:.0f}s', flush=True)
print('HSL_BUILD_DONE', flush=True)
