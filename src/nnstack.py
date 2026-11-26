"""Per-game MLP, the second model family of the first level (next to the LightGBM stacker of src/stack_cv.py). Shared by src/stack_nn.py
(training) and src/predict_stack.py (test time). The quantile transform is written out here, so that training and test use the same code
and only arrays / state dicts (tensors) are saved - no pickled estimators."""
import glob, json, os
import numpy as np, torch, torch.nn as nn
from scipy.special import ndtri


def qt_fit(X, n=1000):
    """Per-feature quantiles of the finite values, [n, d]; a column that is entirely missing stays NaN."""
    X = np.where(np.isfinite(X), X, np.nan).astype(np.float64)
    with np.errstate(all='ignore'): return np.nanquantile(X, np.linspace(0, 1, n), axis=0)


def qt_apply(X, Q):
    """Quantiles -> normal scores (forward / backward interpolation as sklearn's QuantileTransformer), clipped to +-5; missing -> 0.
    Ties get their mid-rank everywhere, also at the minimum / maximum (sklearn sends ties at a bound to the end, and with float32 input
    only does so for bounds near 0 - an artefact not worth copying)."""
    r = np.linspace(0, 1, len(Q)); Z = np.zeros(X.shape, np.float32)
    for j in range(X.shape[1]):
        q = Q[:, j]
        if not np.isfinite(q).all(): continue
        x = X[:, j].astype(np.float64); ok = np.isfinite(x)
        u = .5 * (np.interp(x[ok], q, r) - np.interp(-x[ok], -q[::-1], -r[::-1]))
        Z[ok, j] = np.clip(ndtri(np.clip(u, 1e-7, 1 - 1e-7)), -5, 5)
    return Z


class Net(nn.Module):
    def __init__(s, d_in, d=512, layers=3, drop=.3, n_out=10):
        super().__init__(); L = [nn.Linear(d_in, d)]
        for _ in range(layers): L += [nn.BatchNorm1d(d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d)]
        s.body = nn.Sequential(*L[:-1]); s.head = nn.Linear(d, n_out)

    def forward(s, x): return s.head(s.body(x))


def net_predict(m, x, bs=8192):
    m.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(x), bs): out.append(torch.softmax(m(x[i:i + bs]), 1))
    return torch.cat(out).cpu().numpy().astype(np.float64)


def predict_dir(stack, X, dev='cpu'):
    """Mean probability of all fold x seed models in a stack_nn.py directory; X: raw features [n, d] in the order of its meta['features']."""
    M = json.load(open(os.path.join(stack, 'meta.json'))); P = np.zeros((len(X), 10)); n = 0
    for f in range(M['folds']):
        Z = torch.tensor(qt_apply(X, np.load(os.path.join(stack, f'nn_qt_f{f}.npy'))), device=dev)
        for fn in sorted(glob.glob(os.path.join(stack, f'nn_f{f}_s*.pt'))):  # our own state dicts (tensors only)
            m = Net(X.shape[1], M['params']['d'], M['params']['layers'], M['params']['drop']).to(dev); m.load_state_dict(torch.load(fn, map_location=dev, weights_only=True)); P += net_predict(m, Z); n += 1
    assert n, f'no nn_f*_s*.pt in {stack}'; return P / n
