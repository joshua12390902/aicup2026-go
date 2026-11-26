"""Detect handicap games whose SGF carries no HD[n] tag (fallback for test files without the v1.1 tag).
Handicap games in this dataset have the stones missing from the SGF and the colours flipped, so the handicap star points are
never played and the first stone near each of them is usually White's approach (recorded as ';B[..]'). Per-star-point features
+ a LightGBM multiclass over {0, 2..9}; trained on the packed v1.1 games whose HD tag is the truth (HD1 has no stones -> class 0).
Usage: python src/hd_detect.py --train [--threads 6]   # fit on data_proc/v11, print holdout confusion, save data_proc/hd_detect.txt
       from hd_detect import detect_handicap; detect_handicap(moves)   # used by common.parse_handicap when AICUP_DETECT_HD=1"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import HANDICAP_SGF, HANDICAP_POINTS, sgf_pt, BOARD
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL = os.path.join(ROOT, 'data_proc', 'hd_detect.txt')
STARS = [sgf_pt(x) for x in HANDICAP_SGF[9].split()]  # dd pd dp pp dj pj jd jp jj
CLASSES = [0, 2, 3, 4, 5, 6, 7, 8, 9]
NF = 5 * len(STARS) + 3
_model = None


def region(p, r=2):
    rr, cc = divmod(p, BOARD)
    return np.array([a * BOARD + b for a in range(max(0, rr - r), min(BOARD, rr + r + 1)) for b in range(max(0, cc - r), min(BOARD, cc + r + 1))], np.uint16)


REGIONS = [region(p) for p in STARS]


def features_one(moves):
    """Per star point: played at all, played in the first 20 moves, index / SGF-colour parity / Chebyshev distance of the first move
    within distance 2; plus n_moves and the first move's row, col."""
    moves = np.asarray(moves, np.uint16); n = len(moves); f = []
    for p, reg in zip(STARS, REGIONS):
        hit = np.flatnonzero(moves == p); near = np.flatnonzero(np.isin(moves, reg))
        f += [float(len(hit) > 0), float((hit < 20).any()) if len(hit) else 0.0]
        if len(near):
            i = int(near[0]); q = int(moves[i]); f += [i, i & 1, max(abs(q // BOARD - p // BOARD), abs(q % BOARD - p % BOARD))]
        else:
            f += [999, -1, -1]
    f += [n, moves[0] // BOARD if n else -1, moves[0] % BOARD if n else -1]
    return np.array(f, np.float32)


def features_all(pk):
    """features_one for every packed game, vectorized over the flat move array."""
    N = len(pk.label); mv = np.asarray(pk.moves); ptr = np.asarray(pk.move_ptr); F = np.zeros((N, NF), np.float32)
    for j, (p, reg) in enumerate(zip(STARS, REGIONS)):
        pos = np.flatnonzero(mv == p); gid = np.searchsorted(ptr, pos, 'right') - 1
        F[:, 5 * j] = np.bincount(gid, minlength=N) > 0
        early = (pos - ptr[gid]) < 20; F[:, 5 * j + 1] = np.bincount(gid[early], minlength=N) > 0
        pos = np.flatnonzero(np.isin(mv, reg)); gid = np.searchsorted(ptr, pos, 'right') - 1
        g1, first = np.unique(gid, return_index=True); i = pos[first] - ptr[g1]; q = mv[pos[first]].astype(int)
        F[:, 5 * j + 2] = 999; F[:, 5 * j + 3] = -1; F[:, 5 * j + 4] = -1
        F[g1, 5 * j + 2] = i; F[g1, 5 * j + 3] = i & 1; F[g1, 5 * j + 4] = np.maximum(np.abs(q // BOARD - p // BOARD), np.abs(q % BOARD - p % BOARD))
    n = np.diff(ptr); F[:, -3] = n; F[:, -2] = -1; F[:, -1] = -1; ok = n > 0
    fp = mv[np.minimum(ptr[:-1], len(mv) - 1)].astype(int); F[ok, -2] = fp[ok] // BOARD; F[ok, -1] = fp[ok] % BOARD
    return F


def rule_detect(F):
    """Baseline rule: the largest k whose handicap points were never played in the whole game (0 if none)."""
    unpl = F[:, 0:5 * len(STARS):5] == 0; col = {p: j for j, p in enumerate(STARS)}; out = np.zeros(len(F), int)
    for k in range(2, 10):
        ok = np.all(unpl[:, [col[int(p)] for p in HANDICAP_POINTS[k]]], 1); out[ok] = k
    return out


def confusion(y, pred, name):
    import pandas as pd
    print(f'--- {name}: holdout {len(y)} games; rows = true HD (0 = none/HD1), cols = predicted')
    print(pd.crosstab(pd.Series(y, name='true'), pd.Series(pred, name='pred')).to_string())
    even = y == 0; hd = ~even
    print(f'even games flagged as handicap {(pred[even] != 0).mean() * 100:.3f}%  ({(pred[even] != 0).sum()} of {even.sum()});  '
          f'handicap games detected {(pred[hd] != 0).mean() * 100:.2f}%, exact count {(pred[hd] == y[hd]).mean() * 100:.2f}%;  '
          f'overall exact {(pred == y).mean() * 100:.3f}%')


def detect_handicap(moves):
    global _model
    if _model is None:
        import lightgbm as lgb
        _model = lgb.Booster(model_file=MODEL)
    return CLASSES[int(_model.predict(features_one(moves)[None])[0].argmax())]


def train(a):
    import lightgbm as lgb
    from data import Packed
    pk = Packed(); t = time.time(); F = features_all(pk); print(f'features {F.shape} in {time.time() - t:.0f}s', flush=True)
    y = np.where(pk.hd >= 2, np.minimum(pk.hd, 9), 0).astype(int); yi = np.array([CLASSES.index(int(v)) for v in y])
    hold = np.random.default_rng(0).random(len(y)) < 0.2
    confusion(y[hold], rule_detect(F[hold]), 'rule (largest fully-unplayed pattern)')
    # multiclass boosting diverges on these class counts (963k vs 441) with default leaf settings: cap the leaf outputs and the hessian floor
    params = {'objective': 'multiclass', 'num_class': len(CLASSES), 'learning_rate': 0.05, 'num_leaves': 31, 'min_data_in_leaf': 100, 'min_sum_hessian_in_leaf': 1.0,
              'lambda_l2': 1.0, 'max_delta_step': 1.0, 'feature_fraction': 0.9, 'verbose': -1, 'num_threads': a.threads}
    dtr = lgb.Dataset(F[~hold], yi[~hold]); dva = lgb.Dataset(F[hold], yi[hold], reference=dtr)
    m = lgb.train(params, dtr, 400, valid_sets=[dtr, dva], valid_names=['train', 'valid'], callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(20)])
    pred = np.array(CLASSES)[m.predict(F[hold]).argmax(1)]; confusion(y[hold], pred, f'LightGBM ({m.best_iteration} trees)')
    # consistency of the two feature paths
    for g in np.flatnonzero(hold)[:200]:
        assert np.array_equal(features_one(pk.game(g)[0]), F[g]), g
    m.save_model(MODEL); print('saved', MODEL)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--train', action='store_true'); ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    if a.train: train(a)
