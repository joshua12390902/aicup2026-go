"""Turn KataGo per-move features into one per-game feature row.
Pass-1 shards (main net + human profiles A) and optional pass-2 shards (human-only, profiles B) are merged on key.
Usage: python src/stack_features.py --dirs data_proc/kata data_proc/kata2 --profiles 8k 1d 5d --profiles2 15k 4k 2k 3d 7d --out data_proc/kata_games.pkl"""
import argparse, glob, os, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
ROOT = os.path.join(os.path.dirname(__file__), '..')
SYM_OPP = os.environ.get('AICUP_SYM_OPP', '') not in ('', '0')  # opponent side gets the same feature set as the target side (phase statistics o{open,mid,end}_*, full y_* extras): the opponent evidence channel
RANK_VALUE = {'20k': -20, '15k': -15, '12k': -12, '10k': -10, '8k': -8, '6k': -6, '5k': -5, '4k': -4, '3k': -3, '2k': -2, '1k': -1,
              '1d': 1, '2d': 2, '3d': 3, '4d': 4, '5d': 5, '6d': 6, '7d': 7, '8d': 8, '9d': 9}


def side_stats(lp, rk, wl, ll, lh, idx, prefix, profiles, has_main=True):
    f = {}
    if len(idx) == 0:
        return f
    if has_main:
        x = lp[idx]; f[prefix + 'lp_mean'] = x.mean(); f[prefix + 'lp_std'] = x.std(); f[prefix + 'lp_q10'] = np.quantile(x, .1); f[prefix + 'lp_q90'] = np.quantile(x, .9)
        r = rk[idx]; f[prefix + 'top1'] = (r == 0).mean(); f[prefix + 'top3'] = (r < 3).mean(); f[prefix + 'top10'] = (r < 10).mean(); f[prefix + 'lrank_mean'] = np.log1p(r).mean()
        w = wl[idx]; w = w[~np.isnan(w)]
        if len(w):
            f[prefix + 'wl_mean'] = w.mean(); f[prefix + 'wl_std'] = w.std(); f[prefix + 'wl_q90'] = np.quantile(w, .9); f[prefix + 'wl_big'] = (w > 0.1).mean(); f[prefix + 'wl_huge'] = (w > 0.3).mean()
        l = ll[idx]; l = l[~np.isnan(l)]
        if len(l):
            f[prefix + 'll_mean'] = l.mean(); f[prefix + 'll_q90'] = np.quantile(l, .9); f[prefix + 'll_big'] = (l > 3).mean()
    H = lh[idx]  # [n, P] sorted by rank value
    for j, p in enumerate(profiles):
        f[prefix + f'lh{p}_mean'] = H[:, j].mean(); f[prefix + f'lh{p}_std'] = H[:, j].std()
    for j in range(len(profiles) - 1):
        f[prefix + f'lhd_{profiles[j+1]}_{profiles[j]}'] = (H[:, j + 1] - H[:, j]).mean()
    f[prefix + 'lhd_last_first'] = (H[:, -1] - H[:, 0]).mean()
    best = H.argmax(1)
    for j, p in enumerate(profiles):
        f[prefix + f'best{p}'] = (best == j).mean()
    # per-move posterior over profiles (uniform prior), summed log-lik -> softmax -> expected rank value
    s = H.sum(0); s = s - s.max(); post = np.exp(s); post /= post.sum()
    rv = np.array([RANK_VALUE[p] for p in profiles], np.float32)
    f[prefix + 'post_exp_rank'] = (post * rv).sum(); f[prefix + 'post_argmax'] = rv[post.argmax()]; f[prefix + 'post_entropy'] = -(post * np.log(post + 1e-12)).sum()
    m = H.mean(0); m = m - m.max(); pm = np.exp(m); pm /= pm.sum(); f[prefix + 'postmean_exp_rank'] = (pm * rv).sum()
    return f


def _mle(l, px):
    """Quadratic interpolation of the peak of a log-likelihood curve l over the rank axis px."""
    i = int(np.argmax(l))
    if i == 0 or i == len(l) - 1: return float(px[i])
    x0, x1, x2 = px[i - 1:i + 2]; y0, y1, y2 = l[i - 1:i + 2]
    d = (x0 - x1) * (y1 - y2) - (x1 - x2) * (y0 - y1)
    if abs(d) < 1e-12: return float(px[i])
    return float(np.clip(0.5 * ((x0 ** 2 - x1 ** 2) * (y1 - y2) - (x1 ** 2 - x2 ** 2) * (y0 - y1)) / d, x0, x2))


def _nm(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(x.mean()) if len(x) else np.nan


def _logit(x, eps=0.01):
    x = np.clip(x, eps, 1 - eps); return np.log(x / (1 - x))


def extra_stats(g, T, tgt, opp, lp, rk, wl, ll, wr, ld, lh, profiles, col, first):
    """Features from the per-move statistics that side_stats ignores (notes/research_strength_estimation.md section 7, added 2026-11-03):
    loss variants (Kuboki/Regan), profile-relative surprisal, profile-wise rank of the played move, likelihood MLE variants (clipped,
    disagreement-weighted, by position difficulty, by phase), punish rate, consistency, end-of-game behaviour, locality."""
    f = {}
    if 'ent_human' not in g or g['ent_human'].shape[1] != lh.shape[1]: return f
    P = lh.shape[1]; EH, RH, EM, TM, SS = g['ent_human'], g['rank_human'].astype(float), g['ent_main'], g['top1_main'], g['score_std']
    rv = np.array([RANK_VALUE[p] for p in profiles], float); px = rv + (rv < 0); mid = P // 2
    mv = g.get('moves')
    if mv is not None:
        mv = np.asarray(mv, int); rr, cc = mv // 19, mv % 19; dist = np.full(T, np.nan); dist[1:] = np.maximum(np.abs(rr[1:] - rr[:-1]), np.abs(cc[1:] - cc[:-1]))
        own = np.full(T, np.nan); own[2:] = np.maximum(np.abs(rr[2:] - rr[:-2]), np.abs(cc[2:] - cc[:-2])); line = np.minimum.reduce([rr, 18 - rr, cc, 18 - cc])

    def side(idx, pre, full):
        if len(idx) < 3: return
        v = idx[idx < T - 1]; l, w, before, wb = ll[v], wl[v], ld[v], wr[v]; ok = np.isfinite(l) & np.isfinite(before) & np.isfinite(w) & np.isfinite(wb); v, l, w, before, wb = v[ok], l[ok], w[ok], before[ok], wb[ok]
        if len(v) >= 3:
            f[pre + 'll_med'] = float(np.median(l)); f[pre + 'll_p100'] = float(l[v < 100].mean()) if (v < 100).any() else np.nan; f[pre + 'll_reg'] = float((l / (1 + np.abs(before) / 15)).mean()); f[pre + 'll_std'] = float(l.std())
            und = np.abs(before) < 20; f[pre + 'undec'] = float(und.mean()); f[pre + 'll_undec'] = float(l[und].mean()) if und.any() else np.nan
            close = (wb > .1) & (wb < .9); f[pre + 'close'] = float(close.mean()); f[pre + 'll_close'] = float(l[close].mean()) if close.any() else np.nan
            f[pre + 'wl_logit'] = float((_logit(wb) - _logit(wb - w)).mean())
            for th in (2, 5, 10, 20): f[pre + f'll_gt{th}'] = float((l > th).mean())
        H, E = lh[idx], EH[idx]
        for j, p in enumerate(profiles): f[pre + f'sur{p}'] = _nm(H[:, j] + E[:, j])
        f[pre + 'mle'] = _mle(H.mean(0), px); f[pre + 'mle_cl'] = _mle(np.maximum(H, np.log(.01)).mean(0), px)
        d = np.abs(H[:, -1] - H[:, 0]); f[pre + 'mle_w'] = _mle((H * (d / (d.sum() + 1e-9))[:, None]).sum(0), px)
        e = E[:, mid]; okE = np.isfinite(e)
        if okE.sum() >= 6:
            hi = okE & (e >= np.median(e[okE])); lo = okE & ~hi
            f[pre + 'mle_hiH'] = _mle(H[hi].mean(0), px); f[pre + 'mle_loH'] = _mle(H[lo].mean(0), px); f[pre + 'lhd_hiH'] = float((H[hi, -1] - H[hi, 0]).mean()); f[pre + 'lhd_loH'] = float((H[lo, -1] - H[lo, 0]).mean())
        if full:
            R = RH[idx]
            for j, p in enumerate(profiles): f[pre + f'ht1{p}'] = float((R[:, j] == 0).mean()); f[pre + f'hlr{p}'] = float(np.log1p(np.maximum(R[:, j], 0)).mean())
            f[pre + 'sur_main'] = _nm(lp[idx] + EM[idx]); f[pre + 'gap_main'] = _nm(TM[idx] - np.exp(lp[idx])); f[pre + 'ent_main'] = _nm(EM[idx]); f[pre + 'top1_main'] = _nm(TM[idx]); f[pre + 'sstd'] = _nm(SS[idx])
            x = H[:, mid]; f[pre + 'ac1'] = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if len(x) > 3 and x[:-1].std() > 0 and x[1:].std() > 0 else np.nan
            top3 = rk[idx] < 3; best = cur = 0
            for b in top3:
                cur = cur + 1 if b else 0; best = max(best, cur)
            f[pre + 'streak3'] = best / len(idx)
        r = idx[(idx >= 1) & (idx < T - 1)]; pb = ll[r - 1]; okb = np.isfinite(pb) & np.isfinite(ll[r]); r, pb = r[okb], pb[okb]
        if len(r):
            b = pb > 3; f[pre + 'pun_n'] = float(b.mean())
            if b.any(): f[pre + 'pun_top1'] = float((rk[r[b]] == 0).mean()); f[pre + 'pun_top3'] = float((rk[r[b]] < 3).mean()); f[pre + 'pun_ll'] = float(ll[r[b]].mean())
        ww = wr[idx]; f[pre + 'lost_frac'] = _nm((ww[np.isfinite(ww)] < .05).astype(float)); f[pre + 'won_frac'] = _nm((ww[np.isfinite(ww)] > .95).astype(float))
        if mv is not None:
            dd = dist[idx]; f[pre + 'dist_mean'] = _nm(dd); f[pre + 'local'] = _nm((dd[np.isfinite(dd)] <= 2).astype(float)); f[pre + 'tenuki'] = _nm((dd[np.isfinite(dd)] >= 6).astype(float)); f[pre + 'own_dist'] = _nm(own[idx])
            late = idx[idx >= 40]
            if len(late):
                f[pre + 'dist_late'] = _nm(dist[late]); t6 = late[dist[late] >= 6]; f[pre + 'tenuki_late'] = len(t6) / len(late)
                if len(t6): f[pre + 'tenuki_ll'] = _nm(ll[t6])
            f[pre + 'line1'] = float((line[idx] == 0).mean()); f[pre + 'line2'] = float((line[idx] == 1).mean()); f[pre + 'line3'] = float((line[idx] == 2).mean())

    side(tgt, 'x_', True); side(opp, 'y_', SYM_OPP)
    for name, lo, hi in (('open', 0, 60), ('mid', 60, 160), ('end', 160, 10 ** 9)):
        ii = tgt[(tgt >= lo) & (tgt < hi)]
        if len(ii) >= 3: f[f'x{name}_mle'] = _mle(lh[ii].mean(0), px)
        jj = opp[(opp >= lo) & (opp < hi)]
        if SYM_OPP and len(jj) >= 3: f[f'y{name}_mle'] = _mle(lh[jj].mean(0), px)
    if 'x_mle' in f and 'y_mle' in f: f['d_mle'] = f['x_mle'] - f['y_mle']
    tl = (T - 1 + first) & 1 == col; e = ld[T - 1]; f['e_target_last'] = float(tl); f['e_lead_t'] = float(e if tl else -e) if np.isfinite(e) else np.nan
    return f


def game_row(g, profiles, has_main=True):
    T = len(g['p_main']); col = g['color']; hd = int(g.get('hd', 0))
    if isinstance(col, str): col = 1 if col.strip().upper().startswith('W') else 0  # test CSVs carry 'B'/'W'
    first = 1 if hd >= 2 else 0  # handicap games: move 0 is White's
    lp = np.log(np.clip(g['p_main'], 1e-6, 1)); rk = g['rank_main'].astype(np.float32)
    lh = np.log(np.clip(g['p_human'], 1e-6, 1))
    wr = g['winrate']; ld = g['lead']
    wl = np.full(T, np.nan, np.float32); ll = np.full(T, np.nan, np.float32)
    wl[:-1] = wr[:-1] - (1 - wr[1:]); ll[:-1] = ld[:-1] + ld[1:]
    tgt = np.arange((col + first) & 1, T, 2); opp = np.arange(1 - ((col + first) & 1), T, 2)
    f = {'key': g['key'], 'label': g.get('label', -1), 'player': g.get('player', -1), 'color': col, 'n_moves': T,
         'hd': hd, 'hd1': int(hd == 1), 'hd2p': int(hd >= 2), 'hd_signed': (hd if col == 0 else -hd) if hd >= 2 else 0}  # + : target received stones
    f.update(side_stats(lp, rk, wl, ll, lh, tgt, 't_', profiles, has_main))
    f.update(side_stats(lp, rk, wl, ll, lh, opp, 'o_', profiles, has_main))
    for name, lo, hi in (('open', 0, 60), ('mid', 60, 160), ('end', 160, 10 ** 9)):
        f.update(side_stats(lp, rk, wl, ll, lh, tgt[(tgt >= lo) & (tgt < hi)], f't{name}_', profiles, has_main))
        if SYM_OPP: f.update(side_stats(lp, rk, wl, ll, lh, opp[(opp >= lo) & (opp < hi)], f'o{name}_', profiles, has_main))
    for k in ('lp_mean', 'wl_mean', 'll_mean', 'top3', 'lhd_last_first', 'lrank_mean', 'post_exp_rank'):
        if 't_' + k in f and 'o_' + k in f:
            f['d_' + k] = f['t_' + k] - f['o_' + k]
    if has_main: f.update(extra_stats(g, T, tgt, opp, lp, rk, wl, ll, wr, ld, lh, profiles, col, first))
    if has_main:
        last_wr = wr[-1] if (T - 1) % 2 == col else 1 - wr[-1]
        f['g_final_wr_target'] = last_wr; f['g_abs_lead_mean'] = np.nanmean(np.abs(ld)); f['g_abs_lead_end'] = np.abs(ld[-1]); f['g_wr_swing'] = np.nanstd(wr)
    return f


def load_dir(d):
    out = {}
    for fp in sorted(glob.glob(os.path.join(d, '*.pkl'))):
        for g in pickle.load(open(fp, 'rb')):
            out[g['key']] = g
    return out


def hd_lookup():
    p = os.path.join(ROOT, 'data_proc', 'hd.npy')
    return np.load(p) if os.path.exists(p) else None


def build_table(dirs, profiles, profiles2, profiles3=()):
    """Merge pass dirs on key; concatenate p_human columns; sort profiles by rank value. Returns (DataFrame, sorted profiles).
    Shards extracted before 2026-11-01 lack 'hd'; for training games (int keys) it is filled from data_proc/hd.npy."""
    passes = [load_dir(d) for d in dirs]
    keys = set(passes[0])
    for p in passes[1:]:
        keys &= set(p)
    HD = hd_lookup()
    PK = None
    if any(not isinstance(k, str) for k in keys):
        from data import Packed
        PK = Packed()
    all_prof = list(profiles) + (list(profiles2) if len(dirs) > 1 else []) + (list(profiles3) if len(dirs) > 2 else [])
    assert len(dirs) <= 3, 'at most three passes (profiles / profiles2 / profiles3)'
    order = np.argsort([RANK_VALUE[p] for p in all_prof]); prof_sorted = [all_prof[i] for i in order]
    rows = []
    for k in sorted(keys, key=lambda x: (str(type(x)), x)):
        g = dict(passes[0][k])
        if len(passes) > 1:
            g['p_human'] = np.concatenate([g['p_human']] + [p[k]['p_human'] for p in passes[1:]], axis=1)
        g['p_human'] = g['p_human'][:, order]
        for c in ('ent_human', 'top1_human', 'rank_human'):
            if c in g and g[c].shape[1] == len(order): g[c] = g[c][:, order]
        if 'moves' not in g and PK is not None and not isinstance(k, str): g['moves'] = PK.game(int(k))[0]
        if 'hd' not in g and HD is not None and not isinstance(k, str): g['hd'] = int(HD[int(k)])
        rows.append(game_row(g, prof_sorted, True))
    return pd.DataFrame(rows), prof_sorted


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--dirs', nargs='+', default=[os.path.join(ROOT, 'data_proc', 'kata')])
    ap.add_argument('--profiles', nargs='+', default=['8k', '1d', '5d']); ap.add_argument('--profiles2', nargs='*', default=['15k', '4k', '2k', '3d', '7d'])
    ap.add_argument('--out', default=os.path.join(ROOT, 'data_proc', 'kata_games.pkl')); ap.add_argument('--profiles3', nargs='*', default=[], help='profiles of a third (human-only) pass dir')
    ap.add_argument('--fix-dirs', nargs='*', default=[], help='single-pass dirs (all profiles, extracted with handicap stones) whose games replace rows of the same key')
    ap.add_argument('--fix-profiles', nargs='*', default=['15k', '8k', '4k', '2k', '1d', '3d', '5d', '7d']); ap.add_argument('--fix-profiles2', nargs='*', default=[], help='profiles of a second fix dir (e.g. the extra human-only pass)')
    a = ap.parse_args()
    df, prof = build_table(a.dirs, a.profiles, a.profiles2, a.profiles3)
    if a.fix_dirs:
        fx, pf = build_table(a.fix_dirs, a.fix_profiles, a.fix_profiles2); assert pf == prof, (pf, prof)
        fx = fx[fx['key'].isin(set(df['key']))]  # only games of this table (the fix dir may hold games of other tables)
        n0 = len(df); df = pd.concat([df[~df['key'].isin(set(fx['key']))], fx[df.columns]], ignore_index=True); assert len(df) == n0
        print(f'replaced {len(fx)} rows from fix dirs')
    df.to_pickle(a.out)
    print(df.shape, 'games; profiles', prof, '; label counts', df.label.value_counts().sort_index().tolist())
    if (df.label >= 0).any():
        cols = [c for c in ('t_lp_mean', 't_post_exp_rank', 't_postmean_exp_rank', 'o_post_exp_rank', 'd_post_exp_rank') if c in df]
        print(df.groupby('label')[cols].mean().round(2).to_string())


if __name__ == '__main__':
    main()
