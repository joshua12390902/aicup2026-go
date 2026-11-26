"""E29: first-level 'opponent identity' channel.  Per game: who is the anonymous opponent (experiments/idnet.py: class posterior of the identified labelled player, the
largest player posterior, entropy) + handicap + colour  ->  LightGBM  ->  class posterior of the game's OWN player (in an even game both players hold the same rank at
game time; in a handicap-1 game they are one rank apart, Black lower).  Cross-fitted over the PLAYER folds of the stackers, on all training games with handicap <= 1
(not only the KataGo-analysed ones).  Writes pseudo first-level runs runs/cv_AB<GROUP>oid<TAG><K> (oof.npz with the rows of runs/cv_AB<GROUP>d<K>_v5, meta.json with
fold_priors) that experiments/qset_big.py reads through XCH=, and the predictions for the test games (models fitted on all players).
  python experiments/oid_stack.py OIDFILE TAG [GROUPS=D2,D1] [KS=0]        GROUPS from D2, D1, C3, C1, F (fixed-symmetry stackers runs/cv_ABf*_v5); KS e.g. 0,1,2,3,4
OID_PROFILE=1 adds the rank profiles of the identified players (cross-fitted by player fold; needs topi / topp and test_topi_f / test_topp_f from idnet_feats.py).
OID_PROFILE_ROLE=1 (with OID_PROFILE=1; 2026-11-16) adds the ROLE-MATCHED profiles (12 more columns) and makes the generic label matrix / base rate of all profile
columns per fold (players outside the fold only). OID_PROFILE_MGF=1 alone gives the per-fold generic matrix / base rate WITHOUT the role columns (the clean
reference arm of the role comparison: with the global versions - the default without the role switch, kept so that the channels built before 2026-11-16 can be
reproduced - every label is a 1 / 8,007 part of two dataset-wide constants that all rows share; review 2026-11-16: not exploitable, no measurable effect).
OID_OOF_SEEDS=N (default 1) averages N LightGBM seeds per fold model for the out-of-fold channel.
Debug only: OID_DUMP=<file.npz> saves the feature matrix and stops before any fit; OID_PERM=<f> replaces the labels of the players of player fold f by random
labels inside the profile block (leak test; a redraw, not a permutation, so that paths through label counts show too); OID_PROFILE_MGF=0 keeps the global generic
matrix with OID_PROFILE_ROLE=1 (reproduces the design pilot).
The fitted channel is cached in data_proc/exp/idnet/oidstack_<TAG>.npz with a fingerprint of the identity features (delete it to refit). Training evidence uses the
prior of the fold model that scored the row (meta fold_priors), test evidence the prior of the all-player models (meta prior_test). Every pseudo-run also gets test.npz (key, probs) and meta['prior_test']
for src/predict_stack.py (question models fitted with --xch <pseudo-run>)."""
import json, os, sys, time
import numpy as np, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); f, tag = sys.argv[1], sys.argv[2]; groups = (sys.argv[3] if len(sys.argv) > 3 else 'D2,D1').split(','); KS = [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0').split(',')]; t0 = time.time(); CACHE = f'data_proc/exp/idnet/oidstack_{tag}.npz'
o = np.load(f); idx = o['idx']; g = np.load('data_proc/v11/games.npz'); lab = g['label'][idx].astype(int); pl = g['player'][idx]; hd = g['hd'][idx].astype(np.float32); col = g['color'][idx].astype(np.float32)
zf = np.load('runs/cv_ABD2d0_v5/oof.npz'); pf = np.full(int(max(pl.max(), zf['player'].max())) + 1, -1); pf[zf['player']] = zf['fold']; fold = pf[pl]; ok = (fold >= 0) & (o['train'][:, :10].sum(1) > .5)
PROF = os.environ.get('OID_PROFILE', '0') == '1'; XP = None; XPT = None; ROLE = os.environ.get('OID_PROFILE_ROLE', '0') == '1'; NSEED = int(os.environ.get('OID_OOF_SEEDS', '1')); DUMP = os.environ.get('OID_DUMP', ''); assert PROF or not ROLE, 'OID_PROFILE_ROLE=1 needs OID_PROFILE=1'; assert NSEED >= 1
if PROF:   # rank profiles (2026-11-15, experiments/diag_1115/rank_profile.py): the identified opponent's label is replaced by the distribution of the labels of the players
    # that opponent met in even games (both directions of the confident identifications inside the training set). Cross-fitted by PLAYER fold: the profiles used for the
    # rows of a fold-f player contain no label of any fold-f player; the test rows use the mean of the five cross-fitted versions. Features: posterior x profile over the top-5 players (10) + log samples (1).
    # OID_PROFILE_HD1: '1' (default) handicap-1 games are profile samples too, without a shift (+0.0011 nats over even games only; a one-class shift is worse: the kyu classes span several ranks); 'shift': with the one-class shift; '0': even games only
    MINP = float(os.environ.get('OID_PROFILE_MIN', '0.5')); KAP = float(os.environ.get('OID_PROFILE_KAPPA', '3')); HD1M = os.environ.get('OID_PROFILE_HD1', '1'); HD1P = HD1M != '0'; plab = o['plab']; NPL = len(plab); ti = o['topi'].astype(np.int64); tp = o['topp'].astype(np.float64); pfl = pf[:NPL]
    if os.environ.get('OID_PERM'): assert DUMP, 'OID_PERM is a leak test: use it with OID_DUMP'; mem_ = np.flatnonzero(pfl == int(os.environ['OID_PERM'])); plab = plab.copy(); plab[mem_] = np.random.default_rng(7).integers(0, 10, len(mem_))
    c_ = (o['train'][:, :10].sum(1) > .5) & ((hd == 0) | (HD1P & (hd == 1))) & (tp[:, 0] >= MINP); P_, Q_, W_ = pl[c_].astype(np.int64), ti[c_, 0], tp[c_, 0]; e_ = hd[c_] == 0
    S_ = (np.where(hd[c_] == 1, np.where(col[c_] == 0, 1, -1), 0) if HD1M == 'shift' else np.zeros(int(c_.sum()))).astype(np.int64)   # OID_PROFILE_HD1=1: handicap-1 games too; Black is one rank lower, so rank(opponent) - rank(storing player) = +1 when the storing player is Black
    Mg = np.zeros((10, 10)); np.add.at(Mg, (plab[P_[e_]], plab[Q_[e_]]), W_[e_]); Mg = (Mg + Mg.T) / 2; Mg = Mg / Mg.sum(1, keepdims=True); brate = np.bincount(plab, minlength=10) / NPL
    MGF = os.environ.get('OID_PROFILE_MGF', '1' if ROLE else '0') == '1'   # the generic matrix and the base rate come from the players OUTSIDE the fold only (no global quantity touches a fold-f label); default with the role-matched profiles
    def generic(excl):
        k_ = e_ & (pfl[P_] != excl) & (pfl[Q_] != excl); M = np.zeros((10, 10)); np.add.at(M, (plab[P_[k_]], plab[Q_[k_]]), W_[k_]); M = (M + M.T) / 2; b_ = np.bincount(plab[pfl != excl], minlength=10); return M / M.sum(1, keepdims=True), b_ / b_.sum()
    GEN = [generic(fd) if MGF else (Mg, brate) for fd in range(5)]
    def profiles(excl):
        R = np.zeros((NPL, 10)); k1 = pfl[Q_] != excl; np.add.at(R, (P_[k1], np.clip(plab[Q_[k1]] - S_[k1], 0, 9)), W_[k1]); k2 = pfl[P_] != excl; np.add.at(R, (Q_[k2], np.clip(plab[P_[k2]] + S_[k2], 0, 9)), W_[k2]); n = R.sum(1); return (R + KAP * GEN[excl][0][plab]) / (n + KAP)[:, None], n
    def pfeat(ti_, tp_, R, n, b_=brate): return np.c_[(tp_[:, :, None] * R[ti_]).sum(1) + (1 - tp_.sum(1))[:, None] * b_, (tp_ * np.log1p(n[ti_])).sum(1)].astype(np.float32)
    XP = np.zeros((len(idx), 11), np.float32); Rs = [profiles(fd) for fd in range(5)]
    for fd in range(5): s_ = fold == fd; XP[s_] = pfeat(ti[s_], tp[s_], *Rs[fd], GEN[fd][1])
    # test rows: mean over the five cross-fitted versions (the same 4/5 sample scale as the training rows; design review 2026-11-15), one feature set per identity network
    XPT = [np.mean([pfeat(o['test_topi_f'][k].astype(np.int64), o['test_topp_f'][k].astype(np.float64), *Rs[fd], GEN[fd][1]) for fd in range(5)], 0) for k in range(len(o['test_topi_f']))]; na = np.mean([n_ for _, n_ in Rs], 0); Ra = np.mean([R_ for R_, _ in Rs], 0)
    print(f'rank profiles: {c_.sum()} games ({"even and handicap-1" + (", shifted" if HD1M == "shift" else "") if HD1P else "even"}) with an opponent identified at >= {MINP}; players with >= 10 samples {(na >= 10).sum()} of {NPL}; mean share of a profile on the player\'s own label {Ra[na >= 10, plab[na >= 10]].mean():.3f} (generic {np.mean(np.diag(Mg)[plab[na >= 10]]):.3f})', flush=True)
    if ROLE:
        # Role-matched rank profiles (2026-11-16, design panel 'rating'; reference: research/research_notes/2026-11-16_design_downstream_v3/rating_prof2.py, set 'pcond').
        # The profile above pools even and handicap-1 samples; here the candidate's partners are split by the ROLE the partner held against the candidate (0 even,
        # 1 the partner was Black in a handicap-1 game = one rank lower, 2 White = one rank higher) and a row reads the table of the storing player's own role
        # (from the row's handicap and colour). Shrinkage target (strength KAP2): the candidate's full profile with every handicap-1 sample first moved into the
        # candidate's even-game frame by one RANK (1/3 of the mass to the next class inside the kyu bands, labels 0-3; a whole class for dan) and then moved back by
        # one rank in the direction of the row's role. Same exclusions as profiles(): for the rows of a fold-f player no sample has its label source in fold f.
        # 12 columns: the top-5 mixture (10) + its mean and sd. KAP2 = 5 and the rank step were fixed before any harness run.
        assert HD1M == '1', 'the role-matched profiles need the handicap-1 samples without the class shift'; KAP2 = float(os.environ.get('OID_PROFILE_KAPPA2', '5')); H_ = hd[c_]; C_ = col[c_]; ar10 = np.arange(10.)
        rP = np.where(H_ == 1, np.where(C_ == 0, 1, 2), 0); rQ = np.where(H_ == 1, np.where(C_ == 0, 2, 1), 0); sPQ = np.where(H_ == 1, np.where(C_ == 0, -1, 1), 0)   # edge (P stored, Q identified): role of P as a partner of Q, role of Q as a partner of P, rank(P) - rank(Q)
        def shiftmat(c, s):   # distribution of a label c moved by s (+-1) ranks, on the class scale
            out = np.zeros((len(c), 10)); step = np.where(c <= 3, 1 / 3, 1.); cc = np.clip(c + np.sign(s).astype(int), 0, 9)
            out[np.arange(len(c)), c] += 1 - np.where(s != 0, step, 0); out[np.arange(len(c)), cc] += np.where(s != 0, step, 0); return out
        sQ_ = shiftmat(plab[Q_], sPQ); sP_ = shiftmat(plab[P_], -sPQ)   # the sample added to P's profile on behalf of Q (Q's label in P's even frame) and to Q's profile on behalf of P
        def role_tables(excl):
            k1 = pfl[Q_] != excl; k2 = pfl[P_] != excl; Rr = np.zeros((3, NPL, 10)); np.add.at(Rr, (rQ[k1], P_[k1], plab[Q_[k1]]), W_[k1]); np.add.at(Rr, (rP[k2], Q_[k2], plab[P_[k2]]), W_[k2])
            R = np.zeros((NPL, 10)); np.add.at(R, P_[k1], W_[k1, None] * sQ_[k1]); np.add.at(R, Q_[k2], W_[k2, None] * sP_[k2]); n = R.sum(1); return Rr, (R + KAP * GEN[excl][0][plab]) / (n + KAP)[:, None]
        def rfeat(ti_, tp_, hd_, col_, Rr, R3, b_):
            role = np.where(hd_ == 1, np.where(col_ == 0, 1, 2), 0); hi = (role == 2)[:, None]; lo = (role == 1)[:, None]; acc_ = np.zeros((len(ti_), 10))   # role 2: the storing player is White = one rank above the candidate
            for k in range(ti_.shape[1]):
                j = ti_[:, k]; cnt = Rr[role, j]; Rj = R3[j]; step = np.where(plab[j] <= 3, 1 / 3, 1.)[:, None] * (role != 0)[:, None]; up = np.roll(Rj, 1, 1); up[:, 0] = 0; up[:, 9] += Rj[:, 9]; dn = np.roll(Rj, -1, 1); dn[:, 9] = 0; dn[:, 0] += Rj[:, 0]
                acc_ += tp_[:, k, None] * (cnt + KAP2 * ((1 - step) * Rj + step * np.where(hi, up, np.where(lo, dn, Rj)))) / (cnt.sum(1) + KAP2)[:, None]
            MIX = acc_ + np.clip(1 - tp_.sum(1), 0, 1)[:, None] * b_; MU = MIX @ ar10; return np.c_[MIX, MU, np.sqrt(np.maximum(MIX @ ar10 ** 2 - MU ** 2, 0))].astype(np.float32)
        XR = np.zeros((len(idx), 12), np.float32); RT = [role_tables(fd) for fd in range(5)]
        for fd in range(5): s_ = fold == fd; XR[s_] = rfeat(ti[s_], tp[s_], hd[s_], col[s_], *RT[fd], GEN[fd][1])
        import pandas as pd; tt_ = pd.read_pickle('data_proc/test_feats/test_table.pkl').set_index('key').loc[list(o['test_key'])]; thd = tt_['hd'].values.astype(np.float32); tcol = tt_['color'].values.astype(np.float32)   # the test player's handicap and colour, in the row order of the identity features
        assert set(np.unique(thd)) <= {0., 1.} and np.mean(thd == 1) > .05 and set(np.unique(tcol)) <= {0., 1.}, 'test handicaps outside {0, 1} or no handicap-1 game: the role columns would silently read the even-game table (test files without HD tags?)'
        XRT = [np.mean([rfeat(o['test_topi_f'][k].astype(np.int64), o['test_topp_f'][k].astype(np.float64), thd, tcol, *RT[fd], GEN[fd][1]) for fd in range(5)], 0) for k in range(len(o['test_topi_f']))]
        nr = np.mean([Rr_.sum(2) for Rr_, _ in RT], 0); print(f'role-matched profiles (kappa2 {KAP2}, generic matrix per fold: {MGF}): players with >= 5 samples as even / lower / higher partner {(nr[0] >= 5).sum()} / {(nr[1] >= 5).sum()} / {(nr[2] >= 5).sum()} of {NPL}; test roles even / Black / White {np.mean(thd != 1):.3f} / {np.mean((thd == 1) & (tcol == 0)):.3f} / {np.mean((thd == 1) & (tcol == 1)):.3f}, training {np.mean(hd != 1):.3f} / {np.mean((hd == 1) & (col == 0)):.3f} / {np.mean((hd == 1) & (col == 1)):.3f}', flush=True)
        XP = np.c_[XP, XR]; XPT = [np.c_[a_, b_] for a_, b_ in zip(XPT, XRT)]
X = np.c_[o['train'], hd, col].astype(np.float32) if XP is None else np.c_[o['train'], XP, hd, col].astype(np.float32); TX = None
prm = dict(objective='multiclass', num_class=10, learning_rate=.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=.9, bagging_fraction=.5, bagging_freq=1, lambda_l2=2., verbose=-1, num_threads=6, seed=1)
SIG = np.array([float(np.abs(o['train'][:5000]).sum()), float(np.abs(o['test'][:500]).sum()), float(X.shape[1])] + ([MINP, KAP, float({'0': 0, '1': 1, 'shift': 2}[HD1M])] if PROF else []) + ([1., KAP2, float(MGF)] if ROLE else ([200.] if PROF and MGF else [])) + ([100. + NSEED] if NSEED > 1 else []))   # fingerprint of the identity features this channel is fitted on (+ the options that change the fit)
if DUMP: np.savez(DUMP, X=X, idx=idx, fold=fold, ok=ok, SIG=SIG, **({'topi': ti, 'XT': np.stack(XPT)} if PROF else {})); print(f'OID_DUMP: feature matrix {X.shape} saved to {DUMP}; no fit'); sys.exit(0)
if os.path.exists(CACHE):
    c_ = np.load(CACHE); assert (c_['idx'] == idx).all(); assert 'sig' not in c_.files or (len(c_['sig']) == len(SIG) and np.allclose(c_['sig'], SIG, rtol=1e-6)), f'{CACHE} was fitted on other identity features than {f} (delete it to refit)'; P = c_['oof'].astype(np.float64); ok = c_['ok']; PT = c_['test'].astype(np.float64); PTF = c_['test_f'].astype(np.float64) if 'test_f' in c_.files else None; tk = c_['test_key']; prior_all = c_['prior_all']; print(f'using the cached channel {CACHE}')
else:
    P = np.zeros((len(idx), 10)); pri = {}; r = np.random.default_rng(0)
    for fd in range(5):
        tr = ok & (fold != fd); inner = np.isin(pl, r.choice(np.unique(pl[tr]), int(.1 * len(np.unique(pl[tr]))), replace=False)); a, b = tr & ~inner, tr & inner
        bst = lgb.train(prm, lgb.Dataset(X[a], lab[a]), 600, valid_sets=[lgb.Dataset(X[b], lab[b])], callbacks=[lgb.early_stopping(40, verbose=False)]); Pf = bst.predict(X[fold == fd]); its = [bst.best_iteration]; pri[str(fd)] = (np.bincount(lab[tr], minlength=10) / tr.sum()).tolist()
        for s_ in range(1, NSEED):   # OID_OOF_SEEDS > 1: more models per fold (other inner validation players, other LightGBM seed), outputs averaged - what the test path below does
            inn = np.isin(pl, np.random.default_rng(1000 + 10 * fd + s_).choice(np.unique(pl[tr]), int(.1 * len(np.unique(pl[tr]))), replace=False)); b2 = lgb.train({**prm, 'seed': s_ + 1}, lgb.Dataset(X[tr & ~inn], lab[tr & ~inn]), 600, valid_sets=[lgb.Dataset(X[tr & inn], lab[tr & inn])], callbacks=[lgb.early_stopping(40, verbose=False)]); Pf = Pf + b2.predict(X[fold == fd]); its.append(b2.best_iteration)
        P[fold == fd] = Pf / NSEED if NSEED > 1 else Pf; print(f'fold {fd}: {its} rounds  ({time.time() - t0:.0f}s)' if NSEED > 1 else f'fold {fd}: {bst.best_iteration} rounds  ({time.time() - t0:.0f}s)', flush=True)
    m = ok; y = lab; conf = o['train'][:, 10]; base = np.bincount(y[m], minlength=10) / m.sum()
    print(f'opponent-identity channel alone, per game ({m.sum()} games, out-of-fold by player): accuracy {np.mean(P[m].argmax(1) == y[m]):.4f} (most common class {base.max():.3f}), log-loss {-np.log(P[m, y[m]] + 1e-9).mean():.4f} vs prior {-np.log(base[y[m]]).mean():.4f}')
    for a_, b_ in ((0, .2), (.2, .5), (.5, .9), (.9, 1.01)):
        s = m & (conf >= a_) & (conf < b_); print(f'   largest player posterior in [{a_}, {b_}): {s.sum() / m.sum():.3f} of games; accuracy {np.mean(P[s].argmax(1) == y[s]):.3f}, within one {np.mean(np.abs(P[s].argmax(1) - y[s]) <= 1):.3f}, log-loss {-np.log(P[s, y[s]] + 1e-9).mean():.3f}')
    for hv, cv_ in ((0, 0), (0, 1), (1, 0), (1, 1)):
        s = m & (hd == hv) & (col == cv_); print(f'   HD{hv} {"BW"[cv_]}: accuracy {np.mean(P[s].argmax(1) == y[s]):.3f} log-loss {-np.log(P[s, y[s]] + 1e-9).mean():.3f} (n {s.sum()})')
    # test games: models on all players (5 seeds), features from the fold-averaged identity networks
    T = o['test']; tk = o['test_key']; import pandas as pd
    tt = pd.read_pickle('data_proc/test_feats/test_table.pkl').set_index('key').loc[list(tk)]; hc_ = np.c_[tt['hd'].values.astype(np.float32), tt['color'].values.astype(np.float32)]; PTF = 0
    TXs = [np.c_[t_, hc_].astype(np.float32) for t_ in (o['test_f'] if 'test_f' in o.files else [T])] if XPT is None else [np.c_[t_, x_, hc_].astype(np.float32) for t_, x_ in zip(o['test_f'], XPT)]   # test_f: one feature set per identity network (the distribution of the training rows); the channel outputs are averaged
    for s_ in range(3):
        inner = np.isin(pl, np.random.default_rng(10 + s_).choice(np.unique(pl[ok]), int(.1 * len(np.unique(pl[ok]))), replace=False)); bst = lgb.train({**prm, 'seed': s_ + 1}, lgb.Dataset(X[ok & ~inner], lab[ok & ~inner]), 600, valid_sets=[lgb.Dataset(X[ok & inner], lab[ok & inner])], callbacks=[lgb.early_stopping(40, verbose=False)]); PTF = PTF + np.stack([bst.predict(x_) for x_ in TXs]) / 3
    PT = PTF.mean(0); PTF = PTF if len(TXs) > 1 else None   # mean over the identity networks; the per-network outputs go to test.npz as probs_f (src/predict_stack.py runs the question models once per network)
    os.makedirs('data_proc/exp/idnet', exist_ok=True); np.savez(f'data_proc/exp/idnet/oidstack_{tag}.npz', **({} if PTF is None else {'test_f': PTF.astype(np.float32)}), idx=idx, oof=P.astype(np.float32), ok=ok, test=PT.astype(np.float32), test_key=tk, prior_all=np.bincount(lab[ok], minlength=10) / ok.sum(), sig=SIG, src=np.array(f))
    print(f'test games ({len(TXs)} feature set(s)): mean max class prob {PT.max(1).mean():.3f} (training out-of-fold {P[m].max(1).mean():.3f}); class marginal test {np.round(PT.mean(0), 3)} train {np.round(P[m].mean(0), 3)}  ({time.time() - t0:.0f}s)')
    prior_all = np.bincount(lab[ok], minlength=10) / ok.sum()
pos = np.full(int(idx.max()) + 1, -1); pos[idx] = np.arange(len(idx)); pm = np.asarray(prior_all).tolist()
pri = {str(fd): (np.bincount(lab[ok & (fold != fd)], minlength=10) / (ok & (fold != fd)).sum()).tolist() for fd in range(5)}   # training prior of the model that scored fold fd (2026-11-15 review: until then the built dirs used prior_all for every fold; the harness dirs of the first evaluation used these)
# known, negligible (review 2026-11-15 evening): the rows WITHOUT the channel (handicap >= 2: 4.8% of the stacker rows) get prior_all, so their evidence is log(prior_all / fold prior)
# (at most 0.08 in absolute value, a fold-level constant) instead of exactly 0. Neither the harness evaluation questions (mode 'es': handicap < 2) nor the test (no handicap >= 2 game)
# have such rows; only training questions do. Left as it is so that every channel built so far (t0 ... t2wp and tonight's paired comparisons) shares the same code.
for grp in groups:
    for K in KS:
        cv = f'runs/cv_ABf{"" if K == 0 else "r" + str(K)}_v5' if grp == 'F' else f'runs/cv_AB{grp}d{K}_v5'; d = f'runs/cv_ABfoid{tag}{K}' if grp == 'F' else f'runs/cv_AB{grp}oid{tag}{K}'
        z = np.load(f'{cv}/oof.npz'); key = z['key'].astype(np.int64); assert (pf[z['player']] == z['fold']).all(), f'{cv}: other player folds than runs/cv_ABD2d0_v5'; r_ = np.where(key <= idx.max(), pos[np.minimum(key, idx.max())], -1); Pg = np.tile(prior_all, (len(key), 1)); has = (r_ >= 0); has[has] = ok[r_[has]]; Pg[has] = P[r_[has]]
        os.makedirs(d, exist_ok=True); np.savez(f'{d}/oof.npz', key=z['key'], player=z['player'], label=z['label'], fold=z['fold'], probs=Pg); np.savez(f'{d}/test.npz', key=tk, probs=PT, **({} if PTF is None else {'probs_f': PTF}))
        json.dump({'fold_priors': pri, 'prior_test': pm, 'source': f, 'cv': cv, 'note': 'opponent-identity channel (E29, experiments/oid_stack.py); cross-fitted over players; not a KataGo stacker'}, open(f'{d}/meta.json', 'w'))
        print(f'{d} (rows of {cv}): {len(key)} rows, channel present {has.mean():.3f}, accuracy on these rows {np.mean(Pg[has].argmax(1) == z["label"][has]):.4f}')
