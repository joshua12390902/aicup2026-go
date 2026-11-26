"""Full validation of checkpoints on all pseudo-queries, all target moves, optional 8-fold TTA.
Usage: python src/eval_full.py --ckpt runs/v1/best.pt [more.pt] [--tta]"""
import argparse, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import score_metric, decide, NUM_CLASSES
from data import Packed, PROC, symmetry
from train import build_eval, aggregate
from predict import load, uses_opp


@torch.no_grad()
def logits_of(nets, X, dev, tta, bs=2048):
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]; acc = 0
        for k in (range(8) if tta else [0]):
            x = torch.from_numpy(np.ascontiguousarray(symmetry(xb, k))).to(dev).float().contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                acc = acc + torch.stack([n(x).float() for n in nets]).mean(0)
        out.append((acc / (8 if tta else 1)).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ckpt', nargs='+', required=True); ap.add_argument('--tta', action='store_true')
    ap.add_argument('--cap', type=int, default=0); ap.add_argument('--queries', type=int, default=0); ap.add_argument('--nproc', type=int, default=12); ap.add_argument('--save', default=''); ap.add_argument('--side', default='both', choices=['both', 'target', 'opp'])
    a = ap.parse_args(); dev = torch.device('cuda')
    pk = Packed(); split = np.load(os.path.join(PROC, 'split.npz')); t0 = time.time()
    opp = {uses_opp(c) for c in a.ckpt}; assert len(opp) == 1, 'do not mix checkpoints with different plane sets'; opp = opp.pop()
    X, gptrs, y = build_eval(pk, split, a.queries, a.cap, a.nproc, 0, *opp, side=a.side)
    print(f'{len(y)} queries, {len(X)} positions ({time.time()-t0:.0f}s)', flush=True)
    nets = [load(c, dev) for c in a.ckpt]
    L = logits_of(nets, X, dev, a.tta); probs = aggregate(L, gptrs)
    if a.save:
        ng = np.array([len(g) - 1 for g in gptrs]); np.savez(a.save, probs=probs, y=y, ng=ng); print('saved', a.save)
    am, dc = probs.argmax(1), decide(probs)
    macro = lambda pred: np.mean([score_metric(pred[y == k], y[y == k]) for k in range(NUM_CLASSES) if (y == k).any()])
    print(f'ckpts={a.ckpt} tta={a.tta}: score argmax {score_metric(am, y):.4f} | decide {score_metric(dc, y):.4f} | macro argmax {macro(am):.4f} | macro decide {macro(dc):.4f} | acc {(am==y).mean():.4f} | pos-acc {(L.argmax(1)==np.repeat(y,[g[-1] for g in gptrs])).mean():.4f}')
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), int)
    for t, p in zip(y, dc): cm[t, p] += 1
    print('confusion (rows=true D..6D, cols=pred):'); print(cm)
    ng = np.array([len(g) - 1 for g in gptrs]); d = np.abs(dc - y)
    for lo, hi in [(5, 8), (9, 12), (13, 16), (17, 20)]:
        m = (ng >= lo) & (ng <= hi); print(f'  queries with {lo}-{hi} games: n={m.sum()} score {score_metric(dc[m], y[m]):.4f}')


if __name__ == '__main__':
    main()
