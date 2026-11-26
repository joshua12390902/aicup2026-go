"""Per-game outputs of a fine-tuned human-SL rank model (src/hsl_train.py checkpoint) for stacker features: mean rank logits over the target
player's moves (hsl_0..hsl_9), mean and std of the strength beta (hsl_beta, hsl_beta_sd), number of positions. Games from a kata_games*.pkl
table (int keys = packed game ids) or from test CSVs (keys question_id#k, like predict_stack.py).
  AICUP_PROC=... python src/hsl_game_logits.py --ckpt runs/hsl1/best.pt --games data_proc/kata_gamesA.pkl --out data_proc/hsl_logits_hsl1_A.npz [--cap 0] [--nproc 10]
  AICUP_PROC=... python src/hsl_game_logits.py --ckpt runs/hsl1/best.pt --tests tests/rank_prediction_test_*.csv --out data_proc/test_feats/hsl_logits.npz
Resumable: an existing --out is extended (games already present are skipped)."""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import parse_moves, parse_handicap, NUM_CLASSES
from hsl_data import build_many, unpack, game_inputs, target_positions
from hsl_train import HSLRank
from multiprocessing import Pool


def _test_worker(args):
    key, sgf, color, cap = args; m = parse_moves(sgf); hd = parse_handicap(sgf); col = 1 if str(color).strip().upper().startswith('W') else 0; first = 1 if hd >= 2 else 0
    sel = target_positions(len(m), col, first, cap); b, g, a = game_inputs(m, hd, sel); return key, b, g, a, None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', required=True); ap.add_argument('--games', nargs='*', default=[]); ap.add_argument('--tests', nargs='*', default=[]); ap.add_argument('--out', required=True)
    ap.add_argument('--cap', type=int, default=0, help='max target moves per game, 0 = all'); ap.add_argument('--nproc', type=int, default=10); ap.add_argument('--bs', type=int, default=256); a = ap.parse_args()
    dev = torch.device('cuda')
    if os.environ.get('GPU_FRAC'): torch.cuda.set_per_process_memory_fraction(float(os.environ['GPU_FRAC']))
    model = HSLRank(dev); ck = torch.load(a.ckpt, map_location='cpu', weights_only=False); model.load_state_dict(ck['model']); model.eval()
    done = {}
    if os.path.exists(a.out):
        z = np.load(a.out, allow_pickle=True); done = {k: v for k, v in zip(z['key'].tolist(), z['feat'])}; print('resuming,', len(done), 'games done', flush=True)
    if a.games:
        keys = pd.concat([pd.read_pickle(t)[['key']] for t in a.games])['key'].astype(int).drop_duplicates().tolist(); todo = [k for k in keys if k not in done]
        gen = build_many(todo, a.cap, 'target', nproc=a.nproc)
    else:
        items = []
        for path in a.tests:
            d = pd.read_csv(path)
            for _, r in d.iterrows():
                for k in range(1, int(r['num_games']) + 1):
                    s = r.get(f'sgf_{k}')
                    if isinstance(s, str) and s.strip() and f"{r['question_id']}#{k}" not in done: items.append((f"{r['question_id']}#{k}", s, r[f'color_{k}'], a.cap))
        pool = Pool(a.nproc); gen = pool.imap(_test_worker, items, chunksize=4); todo = items
    print(len(todo), 'games to do', flush=True); t0 = time.time(); n = 0; B, G, A, owners = [], [], [], []
    def flush():
        if not B: return
        x = torch.from_numpy(unpack(np.concatenate(B))).to(dev); g = torch.from_numpy(np.concatenate(G)).to(dev); act = torch.from_numpy(np.concatenate(A).astype(np.int64)).to(dev); L, Bt = [], []
        with torch.no_grad():
            for i in range(0, len(x), a.bs):
                with torch.autocast('cuda', dtype=torch.bfloat16): l, b = model(x[i:i + a.bs], g[i:i + a.bs], act[i:i + a.bs])
                L.append(l.float().cpu().numpy()); Bt.append(b.float().cpu().numpy())
        L = np.concatenate(L); Bt = np.concatenate(Bt); off = 0
        for key, cnt in owners:
            l, b = L[off:off + cnt], Bt[off:off + cnt]; off += cnt; done[key] = np.concatenate([l.mean(0), [b.mean(), b.std() if cnt > 1 else 0.0, cnt]]).astype(np.float32)
        B.clear(); G.clear(); A.clear(); owners.clear()
    for key, b, g, act, _ in gen:
        n += 1
        if len(act) == 0: done[key] = np.full(NUM_CLASSES + 3, np.nan, np.float32); continue
        B.append(b); G.append(g); A.append(act); owners.append((key, len(act)))
        if sum(c for _, c in owners) >= 2048: flush()
        if n % 2000 == 0:
            print(f'  {n}/{len(todo)} games {time.time() - t0:.0f}s', flush=True); flush(); np.savez(a.out, key=np.array(list(done.keys())), feat=np.stack(list(done.values())))
    flush(); np.savez(a.out, key=np.array(list(done.keys())), feat=np.stack(list(done.values()))); print(f'wrote {a.out}: {len(done)} games in {(time.time() - t0) / 60:.1f} min', flush=True)


if __name__ == '__main__':
    main()
