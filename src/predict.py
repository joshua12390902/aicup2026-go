"""Predict on official test CSVs (rank_prediction_test_public/private.csv) and write submission.
Usage: python src/predict.py --ckpt runs/v1/best.pt [runs/v2/best.pt ...] --tests tests/rank_prediction_test_public.csv tests/rank_prediction_test_private.csv --out submission_rank.csv"""
import argparse, os, sys, time
import numpy as np, pandas as pd, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import LEVELS, parse_moves, replay_captures, game_planes, game_planes_all, target_move_indices, decide, plane_count, parse_handicap, setup_first
from model import RankNet, load_weights


def feats(args):
    sgf, color, (use_opp, libs) = args
    m = parse_moves(sgf); setup, first = setup_first(parse_handicap(sgf)); caps = replay_captures(m, setup, first)
    cm = np.asarray([a for a, _ in caps], np.int16); cp = np.asarray([b for _, b in caps], np.uint16)
    col = 1 if str(color).strip().upper().startswith('W') else 0
    idx = target_move_indices(len(m), col, first)
    if len(idx) == 0:
        return None
    if use_opp or libs:
        return game_planes_all(m, cm, cp, col, np.arange(len(m)) if use_opp else idx, libs, setup, first)
    return game_planes(m, cm, cp, col, idx, setup, first)


def uses_opp(ckpt):
    a = torch.load(ckpt, map_location='cpu')['args']
    return (bool(a.get('use_opp', False)), bool(a.get('libs', False)))


def load(ckpt, dev):
    ck = torch.load(ckpt, map_location='cpu'); a = ck['args']
    net = RankNet(a['ch'], a['blocks'], in_planes=plane_count(a.get('use_opp', False), a.get('libs', False)), head=a.get('head', 'flat')).to(dev).to(memory_format=torch.channels_last); load_weights(net, ck['model']); net.eval(); return net


@torch.no_grad()
def game_probs(nets, X, dev, bs=2048):
    """X: planes of several games concatenated. Returns per-position logits averaged over nets."""
    outs = []
    for i in range(0, len(X), bs):
        xb = torch.from_numpy(X[i:i + bs]).to(dev).float().contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            outs.append(torch.stack([n(xb).float() for n in nets]).mean(0).cpu())
    return torch.cat(outs).numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', nargs='+', required=True); ap.add_argument('--tests', nargs='+', required=True)
    ap.add_argument('--out', default='submission_rank.csv'); ap.add_argument('--nproc', type=int, default=12); ap.add_argument('--probs-out', default='')
    a = ap.parse_args()
    dev = torch.device('cuda'); nets = [load(c, dev) for c in a.ckpt]
    opp = {uses_opp(c) for c in a.ckpt}; assert len(opp) == 1, 'do not mix checkpoints with different plane sets in one run'; opp = opp.pop()
    rows = []; all_probs = []
    with Pool(a.nproc) as pool:
        for path in a.tests:
            test = pd.read_csv(path); t0 = time.time()
            for _, r in test.iterrows():
                n = int(r['num_games']) if 'num_games' in r else 20
                pairs = [(r[f'sgf_{i}'], r[f'color_{i}'], opp) for i in range(1, n + 1) if isinstance(r.get(f'sgf_{i}'), str) and r[f'sgf_{i}'].strip()]
                F = [f for f in pool.map(feats, pairs) if f is not None]
                if not F:
                    rows.append([r['question_id'], LEVELS[4]]); all_probs.append(np.full(10, 0.1)); continue
                X = np.concatenate(F); L = game_probs(nets, X, dev)
                gl = []; off = 0
                for f in F:
                    gl.append(L[off:off + len(f)].mean(0)); off += len(f)
                q = np.mean(gl, 0); q = np.exp(q - q.max()); q /= q.sum()
                rows.append([r['question_id'], LEVELS[int(decide(q))]]); all_probs.append(q)
            print(f'{path}: {len(test)} questions in {time.time()-t0:.0f}s', flush=True)
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank']); sub.to_csv(a.out, index=False)
    if a.probs_out: np.save(a.probs_out, np.stack(all_probs))
    print(f'wrote {a.out} ({len(sub)} rows); distribution {sub.pred_rank.value_counts().to_dict()}')


if __name__ == '__main__':
    main()
