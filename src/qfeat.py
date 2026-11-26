"""Question-level features shared by fit_agg_gbm.py (training questions) and predict_stack.py (test questions), so both sides build them
from one piece of code.
  version 1 (old question models): lr_features_pool(ev, G, ii) = evidence of the full per-game stacker (mean, sum, spread, log n) + pooled
            human-SL curves of both sides.
  version 2: + opponent channel: evidence of a per-game stacker that sees only the OPPONENT's side (mean / sum / spread over the games, mean
            over the even games, share of even games). The opponent of an even game has the player's rank and every game brings another
            opponent, so this evidence has half the persistent per-player offset of the player's own moves (PLAN 2026-11-05 17:00).
            + pooled extras: win rate from the final winrate, human-SL rank estimate of both sides and their gap, spread over the games,
            game length, loss differences, colour, handicap size, expected rank of the full stacker (PLAN 2026-11-05 15:00, qfeat).
  info (2026-11-11, E24 / E25, optional): 12 pooled features from two label-free facts the question models never saw -
            who played the last move (the side to move resigns or loses on time, so the last mover won; undefined for counted games) and
            the direction of the handicap-1 games (Black is the lower-ranked side by one rank; hd_signed is 0 for HD <= 1)."""
import numpy as np
from common import NUM_CLASSES
from stack_cv import lr_features, lr_features_pool


def arrays(df, probs):
    """Per-game arrays for chan() and extras(): df = per-game table rows, probs = first-level probabilities of the full stacker (same rows)."""
    c = lambda k: np.nan_to_num(df[k].values.astype(float)) if k in df else np.zeros(len(df))
    d = dict(WR=c('g_final_wr_target'), TP=c('t_postmean_exp_rank'), OP=c('o_postmean_exp_rank'), NM=c('n_moves'), DLL=c('d_ll_mean'), DLP=c('d_lp_mean'), OLL=c('o_ll_mean'),
                COL=c('color'), HD=c('hd'), HS=c('hd_signed'), EX=(np.asarray(probs) * np.arange(NUM_CLASSES)).sum(1))
    d['PW'] = (((d['NM'].astype(int) - 1 + (d['HD'] >= 2).astype(int)) & 1) == d['COL'].astype(int)).astype(float)   # 1 = the player made the last move (= e_target_last of stack_features.py)
    d['HS1'] = np.where(d['HD'] == 1, np.where(d['COL'] == 0, 1., -1.), 0.)   # handicap-1 game: +1 the player is Black (the lower-ranked side), -1 White; 0 = even game or HD >= 2
    return d


def chan(E, hd, ii):
    eq = hd[ii] == 0; a = lr_features(E[ii], len(ii)); b = lr_features(E[ii][eq], int(eq.sum())) if eq.any() else np.zeros(len(a))
    return np.concatenate([a, b[:NUM_CLASSES], [eq.mean()]])


def extras(A, ii, base):
    sd = lambda x: x.std() if len(x) > 1 else 0.0; wr, t, o, hs = A['WR'][ii], A['TP'][ii], A['OP'][ii], A['HS'][ii]; n0 = len(base) - 8  # pooled() ends with mle_t, mle_o, LL, BIG, hds, hd2p, hd1, logW
    eq = A['HD'][ii] < 2; e = lambda x: x[eq].mean() if eq.any() else x.mean()
    return np.array([wr.mean(), (wr > .5).mean(), (wr > .9).mean(), (wr < .1).mean(), t.mean(), o.mean(), (t - o).mean(), base[n0] - base[n0 + 1], sd(t), sd(o), sd(t - o),
                     A['NM'][ii].mean(), sd(A['NM'][ii]), A['DLL'][ii].mean(), A['DLP'][ii].mean(), A['OLL'][ii].mean(), A['COL'][ii].mean(), np.abs(hs).mean(), A['EX'][ii].mean(), sd(A['EX'][ii]),
                     (o + hs).mean(), e(o), e(t), e(wr)])


def info(A, ii):
    """12 pooled features of E24 / E25: 9 on the winner by move-count parity (PW) next to the winner by the engine's final evaluation (WR > .5), 3 on the
    direction of the handicap-1 games (HS1). NaN where a subset of the games is empty (LightGBM handles it)."""
    pw, ew, h_ = A['PW'][ii], (A['WR'][ii] > .5).astype(float), A['HS1'][ii]; h0, h1, sh = A['HD'][ii] == 0, A['HD'][ii] == 1, A['NM'][ii] < 250; m_ = lambda x, s_: x[s_].mean() if s_.any() else np.nan
    return np.array([pw.mean(), m_(pw, h0), m_(pw, h1), (pw * ew).mean(), (pw * (1 - ew)).mean(), ((1 - pw) * ew).mean(), m_(pw, sh), sh.mean(), m_(pw, sh & h0), h_.mean(), (h_ > 0).mean(), (h_ < 0).mean()])


def question(ev, G, ii, evo=None, A=None, use_extras=False, use_info=False):
    """Feature vector of one question (game rows ii). evo: opponent-channel evidence or None; A: arrays() (needed for evo, extras and info)."""
    b = lr_features_pool(ev[ii], G, ii); out = [b]
    if evo is not None: out.append(chan(evo, A['HD'], ii))
    if use_extras: out.append(extras(A, ii, b))
    if use_info: out.append(info(A, ii))
    return np.concatenate(out) if len(out) > 1 else b
