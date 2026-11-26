"""Question-level set model (token = one game): a small Transformer with attention pooling over the per-game outputs of one pipeline
(evidence of the full stacker, evidence of the opponent-channel stacker, human-SL curves of both sides, a few per-game scalars).
Trained by src/fit_qset.py on simulated questions drawn from the out-of-fold per-game outputs; used by src/predict_stack.py --agg qset.
It is about as good as the question GBM (src/fit_agg_gbm.py) and makes different mistakes: the mean of both is the gain (PLAN 2026-11-06)."""
import numpy as np, torch, torch.nn as nn
from common import NUM_CLASSES


def tokens(ev, evo, G, A, info=False):
    """Per-game token features (not normalised). ev / evo: evidence of the full / opponent stacker; G = stack_cv.pool_arrays(table);
    A = qfeat.arrays(table, first-level probabilities). Training and prediction both build the tokens here.
    info (2026-11-11, E24 / E25): two more scalars per game - PW (the player made the last move) and HS1 (direction of a handicap-1 game), see src/qfeat.py."""
    sc = np.stack([G['LL'], G['BIG'], G['hds'], G['hd'], A['WR'], A['TP'], A['OP'], A['TP'] - A['OP'], A['NM'] / 100., A['DLL'], A['DLP'], A['OLL'], A['COL'], A['EX']] + ([A['PW'], A['HS1']] if info else []), 1)
    return np.concatenate([ev, evo, G['LT'], G['LO'], sc], 1).astype(np.float32)


def normalise(X, mu, sd):
    return np.clip((X - np.asarray(mu, np.float32)) / (np.asarray(sd, np.float32) + 1e-6), -6, 6).astype(np.float32)


class QSet(nn.Module):
    def __init__(s, d_in, d=96, layers=2, drop=.1):
        super().__init__(); s.inp = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, drop, batch_first=True, norm_first=True), layers, enable_nested_tensor=False) if layers else None
        s.att = nn.Linear(d, 1); s.head = nn.Sequential(nn.Linear(3 * d + 2, 2 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * d, NUM_CLASSES))

    def forward(s, x, mask):  # x [B, L, d_in], mask [B, L] True = a game; no positions: the games of a question are a set
        h = s.inp(x); h = s.enc(h, src_key_padding_mask=~mask) if s.enc is not None else h; m = mask.unsqueeze(-1).float(); n = m.sum(1); mean = (h * m).sum(1) / n
        w = s.att(h).masked_fill(~mask.unsqueeze(-1), -1e9).softmax(1); return s.head(torch.cat([mean, (h * w).sum(1), mean * n / 10., torch.log(n), n / 20.], -1))


def pad(Xt, qs):
    """Xt: token tensor [games, d]; qs: list of game-row index arrays -> (x [B, L, d], mask [B, L])."""
    L = max(len(i) for i in qs); idx = np.zeros((len(qs), L), np.int64); mk = np.zeros((len(qs), L), bool)
    for j, i in enumerate(qs): idx[j, :len(i)] = i; mk[j, :len(i)] = True
    return Xt[torch.as_tensor(idx, device=Xt.device)], torch.as_tensor(mk, device=Xt.device)


@torch.no_grad()
def predict(models, Xt, qs, bs=2048):
    """Mean class probabilities of the models for the questions qs."""
    out = np.zeros((len(qs), NUM_CLASSES))
    for m in models:
        m.eval()
        for k in range(0, len(qs), bs): x, mk = pad(Xt, qs[k:k + bs]); out[k:k + bs] += m(x, mk).float().softmax(-1).cpu().numpy() / len(models)
    return out
