"""Fit a temperature + per-class log-bias on aggregated query probs to maximize the official metric.
Reports 2-fold cross-validated gain so the estimate is honest. Saves [T, bias...] to <npz>.calib.npy
Usage: python src/calibrate.py runs/v1/val_probs.npz [--balanced]
  --balanced: weight queries by 1/(count of their class) so the objective is the class-uniform (macro) metric,
              which matches a test set with equal questions per rank."""
import sys, numpy as np
sys.path.insert(0, __import__('os').path.dirname(__file__))
from common import score_metric, decide, NUM_CLASSES


def wscore(pred, y, w=None):
    """Official metric, optionally weighted per query (w sums to 1)."""
    d = np.abs(np.asarray(pred) - np.asarray(y)); s = np.where(d == 0, 1.0, np.where(d == 1, np.exp(-1), 0.0))
    return float(s.mean() if w is None else (s * w).sum())


def class_weights(y):
    c = np.bincount(y, minlength=NUM_CLASSES).astype(float); w = 1.0 / c[y]; return w / w.sum()


def fit_bias(logp, y, w=None, iters=6, grid=np.linspace(-1.5, 1.5, 61)):
    """Returns (T, b): logits are transformed as logp / T + b."""
    b = np.zeros(NUM_CLASSES); T = 1.0
    for _ in range(iters):
        best = -1
        for t in np.linspace(0.3, 3.0, 28):
            sc = wscore(decide(softmax(logp / t + b)), y, w)
            if sc > best: best, T = sc, t
        logp_t = logp / T
        for k in range(NUM_CLASSES):
            best, bv = -1, 0
            for v in grid:
                bb = b.copy(); bb[k] = v
                s = wscore(decide(softmax(logp_t + bb)), y, w)
                if s > best: best, bv = s, v
            b[k] = bv
    return T, b


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def main():
    balanced = '--balanced' in sys.argv
    d = np.load(sys.argv[1]); probs, y = d['probs'], d['y']; logp = np.log(probs + 1e-9)
    W = class_weights(y) if balanced else None
    tag = 'macro' if balanced else 'micro'
    print(f'raw ({tag}): argmax {wscore(probs.argmax(1), y, W):.4f} decide {wscore(decide(probs), y, W):.4f}')
    rng = np.random.default_rng(0); perm = rng.permutation(len(y)); half = len(y) // 2
    folds = [(perm[:half], perm[half:]), (perm[half:], perm[:half])]
    cv = []
    for tr, te in folds:
        wtr = class_weights(y[tr]) if balanced else None; wte = class_weights(y[te]) if balanced else None
        T, b = fit_bias(logp[tr], y[tr], wtr); cv.append(wscore(decide(softmax(logp[te] / T + b)), y[te], wte))
        print(f'  fold T={T:.2f} bias', b.round(2), f'held-out {cv[-1]:.4f}')
    print(f'2-fold CV calibrated score ({tag}): {np.mean(cv):.4f}')
    T, b = fit_bias(logp, y, W); np.save(sys.argv[1].replace('.npz', '.calib.npy'), np.concatenate([[T], b]))
    print(f'full-fit T={T:.2f} bias', b.round(2), f'(in-sample {wscore(decide(softmax(logp / T + b)), y, W):.4f})')
    print('pred distribution after calib:', np.bincount(decide(softmax(logp / T + b)), minlength=10).tolist(), '| true:', np.bincount(y, minlength=10).tolist())


if __name__ == '__main__':
    main()
