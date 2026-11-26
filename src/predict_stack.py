"""End-to-end test-time pipeline: official test CSVs -> KataGo features (2 passes) -> CNN per-game logits
-> LightGBM per-game probs -> per-question aggregation -> metric-aware decision -> submission CSV.
Usage: python src/predict_stack.py --tests tests/rank_prediction_test_public.csv tests/rank_prediction_test_private.csv \
         --stack runs/stack_kata_cnn --cnn-ckpt runs/v4_libs_ema/best.pt --workdir data_proc/test_feats --out submission_rank.csv [--calib]
   or with a cross-validated stacker (src/stack_cv.py): --stack runs/cv_k8r3 --agg prior_once|lr [--prior-target uniform|natural]
   prior_once: per game log p - log(train prior) -> mean over the question -> / T(n) -> + log(target prior) -> decide
   lr:         player-level logistic regression on (mean, n*mean, std of the evidence, log n)"""
import argparse, glob, json, os, subprocess, sys, time
import numpy as np, pandas as pd, torch, lightgbm as lgb
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import LEVELS, decide, parse_handicap
from stack_features import build_table
from stack import add_cnn, add_cnn_side
from stack_cv import pool_arrays, lr_features_pool
from qfeat import arrays, question, chan
from qset import QSet, tokens, normalise, predict as qset_predict
from qset_mt import MTSet, predict_mt
from nnstack import predict_dir as nn_predict_dir
from predict import load, uses_opp, feats, game_probs
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
PY = sys.executable


def run_kata(tests, out_dir, profiles, main_model, skip_main):
    cmd = [PY, '-I', os.path.join(ROOT, 'src', 'kata_features.py'), '--test', *tests, '--out', out_dir, '--skip-done', '--cfg', os.environ.get('KATA_CFG', 'analysis.cfg'), '--profiles', *profiles, '--main-model', main_model]  # --skip-done: rerunning after an interruption continues from the saved shards
    if skip_main: cmd.append('--skip-main')
    print('>>', ' '.join(cmd), flush=True); subprocess.run(cmd, check=True)


def cnn_logits_for_tests(tests, ckpt, nproc):
    """Per-game mean CNN logits over all positions, and per side (target's moves / opponent's moves) for opponent-aware checkpoints."""
    dev = torch.device('cuda'); net = load(ckpt, dev); opp = uses_opp(ckpt)
    out = {}; side = {}
    with Pool(nproc) as pool:
        for path in tests:
            df = pd.read_csv(path)
            for _, r in df.iterrows():
                n = int(r['num_games'])
                pairs = [(f"{r['question_id']}#{k}", r[f'sgf_{k}'], r[f'color_{k}']) for k in range(1, n + 1) if isinstance(r.get(f'sgf_{k}'), str) and r[f'sgf_{k}'].strip()]
                F = pool.map(feats, [(s, c, opp) for _, s, c in pairs])
                for (key, sgf, color), f in zip(pairs, F):
                    if f is None: continue
                    L = game_probs([net], f, dev); out[key] = L.mean(0)
                    if opp[0]:  # positions are all moves in order; the target's have parity (colour + first)
                        col = 1 if str(color).strip().upper().startswith('W') else 0; first = 1 if parse_handicap(sgf) >= 2 else 0; mt = ((np.arange(len(L)) - ((col + first) & 1)) % 2) == 0
                        side[key] = (L[mt].mean(0) if mt.any() else np.zeros(10, np.float32), L[~mt].mean(0) if (~mt).any() else np.zeros(10, np.float32))
    return out, side


def cnn_logits_cached(tests, ckpt, nproc):
    """cnn_logits_for_tests with a disk cache (2026-11-16): every run of this script recomputed the CNN logits of all test games on the GPU (10,000 games; the
    slowest step, repeated for each of the 24-32 family / group files of a build). The logits depend only on the checkpoint and the test files, so they are computed
    once and stored under data_proc/cnn_test_cache/ (key: paths, sizes and mtimes). AICUP_CNN_CACHE=0 disables the cache."""
    import hashlib, pickle
    if os.environ.get('AICUP_CNN_CACHE') == '0': return cnn_logits_for_tests(tests, ckpt, nproc)
    src_ = os.path.dirname(os.path.abspath(__file__)); code = [hashlib.md5(open(os.path.join(src_, f), 'rb').read()).hexdigest() for f in ('predict.py', 'common.py', 'model.py') if os.path.exists(os.path.join(src_, f))]   # review 2026-11-16: the logits also depend on the feature / model code and on the handicap detection switches
    hdf = os.path.join(os.path.dirname(src_), 'data_proc', 'hd_detect.txt'); env = [os.environ.get('AICUP_DETECT_HD', ''), os.environ.get('AICUP_STRICT_SGF', ''), f'{os.path.getsize(hdf)}:{int(os.path.getmtime(hdf))}' if os.path.exists(hdf) else '']
    sig = hashlib.md5('|'.join([f'{os.path.abspath(f)}:{os.path.getsize(f)}:{int(os.path.getmtime(f))}' for f in [ckpt] + sorted(tests)] + code + env).encode()).hexdigest()[:16]
    cdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data_proc', 'cnn_test_cache'); f = os.path.join(cdir, f'cnn_logits_{sig}.pkl')
    if os.path.exists(f):
        with open(f, 'rb') as fh: out, side = pickle.load(fh)   # our own file (numpy arrays keyed by question#game)
        print(f'CNN logits of {len(out)} test games from the cache {f}', flush=True); return out, side
    out, side = cnn_logits_for_tests(tests, ckpt, nproc)
    try:
        os.makedirs(cdir, exist_ok=True); tmp = f'{f}.tmp{os.getpid()}'
        with open(tmp, 'wb') as fh: pickle.dump((out, side), fh)
        os.replace(tmp, f)   # atomic: parallel runs that all missed the cache write identical content
    except OSError as e: print(f'*** could not write the CNN logit cache {f}: {e} (the run continues with the logits just computed) ***', flush=True)
    return out, side


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tests', nargs='+', required=True); ap.add_argument('--stack', nargs='+', required=True, help='one cv_ stacker, or several seeds of it with --agg gbm_pool: each predicts the question on its own, probabilities averaged')
    ap.add_argument('--cnn-ckpt', default=''); ap.add_argument('--workdir', required=True); ap.add_argument('--out', default='submission_rank.csv')
    ap.add_argument('--profiles', nargs='+', default=['rank_8k', 'rank_1d', 'rank_5d']); ap.add_argument('--profiles2', nargs='*', default=['rank_15k', 'rank_4k', 'rank_2k', 'rank_3d', 'rank_7d'])
    ap.add_argument('--profiles3', nargs='*', default=[], help='third human-only pass (e.g. rank_6k rank_3k rank_1k for the 11-profile stackers)')
    ap.add_argument('--skip-kata', action='store_true', help='reuse existing kata features in workdir'); ap.add_argument('--calib', action='store_true'); ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--prior-correct', action='store_true', help='divide by the training class prior (meta.json train_prior) so predictions assume equal questions per rank')
    ap.add_argument('--agg', default='mean_logp', choices=['mean_logp', 'prior_once', 'lr', 'lr_pool', 'gbm_pool', 'qset'], help='question aggregation (prior_once / lr / lr_pool need a cv_ stacker; lr_pool adds question-level pooled humanSL features)')
    ap.add_argument('--prior-target', default='uniform', choices=['uniform', 'natural'], help='prior added once per question for --agg prior_once')
    ap.add_argument('--agg-prefix', default='agg_gbm', help='file name prefix of the question models in each stacker dir (fit_agg_gbm.py --out-prefix)')
    a = ap.parse_args(); t0 = time.time()
    metas = [json.load(open(os.path.join(s, 'meta.json'))) for s in a.stack]; meta = metas[0]; feats_list = meta['features']
    assert all(m['features'] == feats_list for m in metas) and (len(a.stack) == 1 or a.agg in ('gbm_pool', 'qset')), 'several stackers need the same features and --agg gbm_pool or qset'
    d1, d2, d3 = os.path.join(a.workdir, 'kata1'), os.path.join(a.workdir, 'kata2'), os.path.join(a.workdir, 'kata3')
    if not a.skip_kata:
        run_kata(a.tests, d1, a.profiles, 'kata1-b18c384nbt.bin.gz', False)
        if a.profiles2: run_kata(a.tests, d2, a.profiles2, 'b18c384nbt-humanv0.bin.gz', True)
        if a.profiles3: run_kata(a.tests, d3, a.profiles3, 'b18c384nbt-humanv0.bin.gz', True)
    elif a.profiles3 and not os.path.isdir(d3):  # reuse passes 1+2, run only the new pass
        run_kata(a.tests, d3, a.profiles3, 'b18c384nbt-humanv0.bin.gz', True)
    dirs = [d1] + ([d2] if a.profiles2 else []) + ([d3] if a.profiles3 else [])
    df, prof = build_table(dirs, [p.replace('rank_', '') for p in a.profiles], [p.replace('rank_', '') for p in a.profiles2], [p.replace('rank_', '') for p in a.profiles3])
    print(f'kata features for {len(df)} games, profiles {prof}  ({(time.time()-t0)/60:.1f} min)', flush=True)
    want_n = pd.concat([pd.read_csv(p)[['question_id', 'num_games']] for p in a.tests]).set_index('question_id')['num_games']; got_n = pd.Series([k.split('#')[0] for k in df['key']]).value_counts()
    short = {q: (int(got_n.get(q, 0)), int(n)) for q, n in want_n.items() if got_n.get(q, 0) != n}   # review 2026-11-08: a KataGo timeout / engine error drops the game upstream without stopping anything
    if short: print(f'*** {len(short)} questions with another number of games in the feature table than num_games (got, expected): {dict(list(short.items())[:5])} ***', flush=True); assert os.environ.get('AICUP_ALLOW_MISSING') == '1', 'set AICUP_ALLOW_MISSING=1 to predict from the games present anyway'
    if a.cnn_ckpt:
        L, S = cnn_logits_cached(a.tests, a.cnn_ckpt, a.nproc); z10 = np.zeros(10, np.float32)
        missing_cnn = [k for k in df['key'] if k not in L]; assert not missing_cnn or os.environ.get('AICUP_ALLOW_MISSING') == '1', f'{len(missing_cnn)} games without CNN logits (e.g. {missing_cnn[:3]}); these used to be zero-filled silently'   # review 2026-11-08
        add_cnn(df, np.stack([L.get(k, z10) for k in df['key']]))
        if S: add_cnn_side(df, np.stack([S.get(k, (z10, z10))[0] for k in df['key']]), np.stack([S.get(k, (z10, z10))[1] for k in df['key']]))
    for c in feats_list:
        if c not in df: df[c] = np.nan
    allnan = [c for c in feats_list if df[c].isna().all()]; assert not allnan, f'features missing from the test table (all NaN): {allnan[:10]}'   # review 2026-11-07
    tt_ = os.path.join(a.workdir, 'test_table.pkl'); df.to_pickle(f'{tt_}.tmp{os.getpid()}'); os.replace(f'{tt_}.tmp{os.getpid()}', tt_)  # per-game feature table, for adversarial validation (src/adv_val.py) and the identity diagnostics; atomic (2026-11-16): several prediction runs rewrite it while other scripts read it
    def first_level(stack, cols=None):
        sm = json.load(open(os.path.join(stack, 'meta.json'))); kind = sm.get('kind', 'gbm')   # 'nn' / 'mix': per-game MLP and its mean with the stacker (src/stack_nn.py)
        if kind == 'mix': return sum(w * first_level(p_) for p_, w in zip(sm['parts'], sm['weights']))
        cols = sm.get('features', feats_list) if cols is None else cols
        for c in cols:
            if c not in df: df[c] = np.nan
        allnan = [c for c in cols if df[c].isna().all()]; assert not allnan, f'{stack}: features missing from the test table (all NaN): {allnan[:10]}'   # review 2026-11-08: the check above covers only the main stacker
        if kind == 'nn': return nn_predict_dir(stack, df[cols].values.astype(np.float32))
        models = sorted(f for f in os.listdir(stack) if f.startswith('model') and f.endswith('.txt'))  # model.txt + model_1.txt ... (multi-seed)
        return np.mean([lgb.Booster(model_file=os.path.join(stack, m)).predict(df[cols].values.astype(np.float32)) for m in models], 0)
    P = first_level(a.stack[0]); logp = np.log(P + 1e-9)
    def xch_test(dirs):   # extra evidence channels (2026-11-15, E29): <dir>/test.npz (key, probs) + meta['prior_test'] -> evidence on the rows of df
        out = []   # one array per channel dir: [rows, classes], or [networks, rows, classes] when the dir has one channel output per identity network (probs_f)
        for d_ in dirs or []:
            zt = np.load(os.path.join(d_, 'test.npz')); mt_ = json.load(open(os.path.join(d_, 'meta.json'))); pos_ = {k: i for i, k in enumerate(zt['key'].astype(str))}; rr = np.array([pos_[k] for k in df['key'].astype(str)])
            pern = 'probs_f' in zt.files and os.environ.get('AICUP_XCH_PERNET', '1') != '0'   # per network: the question models see what they were trained on (one network per game) and their posteriors are averaged
            out.append(np.log((zt['probs_f'][:, rr] if pern else zt['probs'][rr]) + 1e-9) - np.log(np.asarray(mt_['prior_test'])))
        return out
    def xch_sets(exs):   # -> one list of [rows, classes] arrays per identity network (a single list, possibly empty, when the channels are not per network)
        nn_ = max([E_.shape[0] for E_ in exs if E_.ndim == 3] or [1]); return [[(E_[j] if E_.ndim == 3 else E_) for E_ in exs] for j in range(nn_)]
    if a.prior_correct:
        prior = meta.get('train_prior')
        if prior is None:  # older stackers: recompute from their training table(s) and the player split
            tabs = meta.get('table', [os.path.join(ROOT, 'data_proc', 'kata_games.pkl')]); tabs = [tabs] if isinstance(tabs, str) else tabs
            tr = pd.concat([pd.read_pickle(t) for t in tabs]); vp = set(np.load(os.path.join(ROOT, 'data_proc', 'split.npz'))['val_players'].tolist())
            prior = (np.bincount(tr.label[~tr.player.isin(vp)].values.astype(int), minlength=len(LEVELS)) / (~tr.player.isin(vp)).sum()).tolist()
        logp = logp - np.log(np.asarray(prior)); print('prior correction with train prior', np.round(prior, 3).tolist())
    df['qid'] = [k.split('#')[0] for k in df['key']]
    if a.agg == 'mean_logp':
        G = pd.DataFrame(logp).groupby(df['qid'].values).mean()
        Z = G.values
        if a.calib:
            c = np.load(os.path.join(a.stack[0], 'val_group_probs.calib.npy')); Z = Z / c[0] + c[1:]
        qids = G.index
    else:
        prior_tr = np.mean([np.asarray(v) for v in meta['fold_priors'].values()], 0)
        ev = logp - np.log(prior_tr); rows = []; qids = []; G = pool_arrays(df) if a.agg in ('lr_pool', 'gbm_pool', 'qset') else None
        pipes = []  # (evidence per game, question models) of each stacker
        if a.agg == 'gbm_pool':
            for k, (s, m) in enumerate(zip(a.stack, metas)):
                gbm = [lgb.Booster(model_file=f) for f in sorted(glob.glob(os.path.join(s, f'{a.agg_prefix}_s*.txt')))]; assert G is not None and gbm, f'gbm_pool needs the 11-profile table columns and src/fit_agg_gbm.py models in {s}'
                Ps = P if k == 0 else first_level(s); es = ev if k == 0 else np.log(Ps + 1e-9) - np.log(np.mean([np.asarray(v) for v in m['fold_priors'].values()], 0))
                qmf = os.path.join(s, f'{a.agg_prefix}_meta.json'); qm = json.load(open(qmf)) if os.path.exists(qmf) else {'version': 1, 'chan': '', 'extras': False}; evo = None; Aq = arrays(df, Ps) if (qm.get('chan') or qm.get('extras') or qm.get('info') or qm.get('xch')) else None
                if qm.get('chan'):  # opponent channel: a stacker on the opponent-side features (its own feature list and priors)
                    cm = json.load(open(os.path.join(qm['chan'], 'meta.json'))); evo = np.log(first_level(qm['chan'], cm['features']) + 1e-9) - np.log(np.mean([np.asarray(v) for v in cm['fold_priors'].values()], 0))
                pipes.append((es, gbm, evo, Aq, bool(qm.get('extras')), qm.get('nfeat'), bool(qm.get('info')), xch_sets(xch_test(qm.get('xch')))))
            print(f'{len(pipes)} pipelines, {sum(len(p_[1]) for p_ in pipes)} question models, opponent channel in {sum(p_[2] is not None for p_ in pipes)}, extras in {sum(p_[4] for p_ in pipes)}', flush=True)
        if a.agg == 'lr_pool': assert G is not None and meta.get('lr_pool'), 'lr_pool needs the 8/11-profile table columns and a stacker whose meta has lr_pool (stack_cv.py --refit-lr)'
        if a.agg == 'qset':  # set models of every pipeline (src/fit_qset.py, src/qset.py); all questions in one batch
            groups = [(q, ii.values) for q, ii in pd.Series(np.arange(len(df))).groupby(df['qid'].values)]; PQ = []; assert G is not None, 'qset needs the 11-profile table columns'
            for k, (s, m) in enumerate(zip(a.stack, metas)):
                qm = json.load(open(os.path.join(s, f'{a.agg_prefix}_meta.json'))); assert list(G['prof']) == list(qm['profiles']), (G['prof'], qm['profiles'])
                Ps = P if k == 0 else first_level(s); es = ev if k == 0 else np.log(Ps + 1e-9) - np.log(np.mean([np.asarray(v) for v in m['fold_priors'].values()], 0))
                cm = json.load(open(os.path.join(qm['chan'], 'meta.json'))); evo = np.log(first_level(qm['chan'], cm['features']) + 1e-9) - np.log(np.mean([np.asarray(v) for v in cm['fold_priors'].values()], 0))
                X0 = tokens(es, evo, G, arrays(df, Ps), bool(qm.get('info'))); Xs = [(np.concatenate([X0] + [E_.astype(X0.dtype) for E_ in es_], 1) if es_ else X0) for es_ in xch_sets(xch_test(qm.get('xch')))]; assert all(X.shape[1] == qm['nfeat'] for X in Xs), (Xs[0].shape, qm['nfeat']); assert isinstance(qm['sd'], list) and len(qm['sd']) == len(qm['mu']) == qm['nfeat'], f'{s}/{a.agg_prefix}_meta.json: mu / sd are not per-feature arrays (2026-11-12)'; ms = []
                for f in sorted(glob.glob(os.path.join(s, f'{a.agg_prefix}_s*.pt'))):  # our own state dicts (tensors only)
                    mdl = (MTSet if qm.get('mt') else QSet)(qm['nfeat'], qm['d'], qm['layers'], qm['drop']); mdl.load_state_dict(torch.load(f, map_location='cpu', weights_only=True)); ms.append(mdl)
                assert ms, f'no {a.agg_prefix}_s*.pt in {s}'; qs_ = [g for _, g in groups]; PQ.append(np.mean([(predict_mt(ms, Xt, qs_, qm['w_gauss']) if qm.get('mt') else qset_predict(ms, Xt, qs_)) for Xt in (torch.tensor(normalise(X, qm['mu'], qm['sd'])) for X in Xs)], 0) if len(Xs) > 1 else (predict_mt(ms, torch.tensor(normalise(Xs[0], qm['mu'], qm['sd'])), qs_, qm['w_gauss']) if qm.get('mt') else qset_predict(ms, torch.tensor(normalise(Xs[0], qm['mu'], qm['sd'])), qs_))); nq = len(ms)
            print(f'{len(PQ)} pipelines, {nq} {"multi-task " if qm.get("mt") else ""}set models each', flush=True)
            Z = np.log(np.mean(PQ, 0) + 1e-9) - (np.log(np.asarray(meta['prior_natural_players'])) if a.prior_target == 'uniform' else 0.); qids = np.asarray([q for q, _ in groups])  # trained on natural-prior questions
        else:
            PB = None
            if a.agg == 'gbm_pool' and os.environ.get('AICUP_GBM_BATCH') == '1':
                # batched question GBMs (2026-11-16): the loop below calls predict once per question, pipeline and booster (20,000 calls on 5 rows each, the bulk of
                # the run time); here every booster predicts all questions x identity networks at once. Same features, same averages in the same order.
                PB = []; qg_ = [ii.values for _, ii in pd.Series(np.arange(len(df))).groupby(df['qid'].values)]
                for e, g, evo, Aq, ex, nf, inf, exs in pipes:
                    XS = np.stack([np.stack([np.concatenate([x] + [chan(E_, Aq['HD'], iv) for E_ in es_]) for es_ in exs]) for iv in qg_ for x in [question(e, G, iv, evo, Aq, ex, inf)]]); assert nf is None or XS.shape[2] == nf, (XS.shape, nf)
                    Qn, Nn, Fn = XS.shape; PB.append(np.mean([b.predict(XS.reshape(Qn * Nn, Fn)).reshape(Qn, Nn, -1).mean(1) for b in g], 0))   # [questions, classes] per pipeline
                print(f'batched question GBMs: {len(PB)} pipelines x {PB[0].shape[0]} questions', flush=True)
            for qi_, (qid, ii) in enumerate(pd.Series(np.arange(len(df))).groupby(df['qid'].values)):
                E = ev[ii.values]; n = len(E); qids.append(qid)
                if a.agg == 'gbm_pool':
                    pq = [] if PB is None else [P_[qi_] for P_ in PB]
                    for e, g, evo, Aq, ex, nf, inf, exs in (pipes if PB is None else []):
                        x = question(e, G, ii.values, evo, Aq, ex, inf); xs = np.stack([np.concatenate([x] + [chan(E_, Aq['HD'], ii.values) for E_ in es_]) for es_ in exs]); assert nf is None or xs.shape[1] == nf, (xs.shape, nf); pq.append(np.mean([b.predict(xs).mean(0) for b in g], 0))   # exs: one channel set per identity network (a single empty set without --xch)
                    z = np.log(np.mean(pq, 0) + 1e-9)  # trained on natural-prior questions, like the LR
                    if a.prior_target == 'uniform': z = z - np.log(np.asarray(meta['prior_natural_players']))
                    rows.append(z)
                elif a.agg == 'prior_once':
                    tab = {int(k): float(v) for k, v in meta['T_by_n'].items()}; ks = np.array(sorted(tab)); T = float(np.interp(np.log(n), np.log(ks), [tab[k] for k in ks]))
                    add = 0.0 if a.prior_target == 'uniform' else np.log(np.asarray(meta['prior_natural_players']))
                    rows.append(E.mean(0) / T + add)
                else:
                    lr = meta['lr_pool'] if a.agg == 'lr_pool' else meta['lr']; m = E.mean(0); sdv = E.std(0) if n > 1 else np.zeros(len(m))
                    feat = lr_features_pool(E, G, ii.values) if a.agg == 'lr_pool' else np.concatenate([m, m * n, sdv, [np.log(n)]])
                    x = (feat - np.asarray(lr['mu'])) / np.asarray(lr['sd'])
                    z = np.asarray(lr['coef']) @ x + np.asarray(lr['intercept'])  # the LR learned the natural (players-per-class) prior of its training questions
                    if a.prior_target == 'uniform': z = z - np.log(np.asarray(meta['prior_natural_players']))
                    rows.append(z)
            Z = np.stack(rows); qids = np.asarray(qids)
        print(f'aggregation {a.agg} (target prior {a.prior_target}) over {len(qids)} questions; train prior removed {np.round(prior_tr, 3).tolist()}')
    Q = np.exp(Z - Z.max(1, keepdims=True)); Q /= Q.sum(1, keepdims=True)
    pred = dict(zip(qids, decide(Q))); want = [q for path in a.tests for q in pd.read_csv(path)['question_id']]; missing = [q for q in want if q not in pred]
    assert not missing, f'{len(missing)} test questions have no prediction (e.g. {missing[:5]}); until 2026-11-08 these were silently answered {LEVELS[3]}'   # review 2026-11-08
    rows = [[q, LEVELS[int(pred[q])]] for q in want]
    sub = pd.DataFrame(rows, columns=['question_id', 'pred_rank']); sub.to_csv(a.out, index=False)
    np.savez(os.path.splitext(a.out)[0] + '_probs.npz', qid=np.asarray(qids).astype(str), probs=Q)  # per output: the natural and uniform runs share a workdir; src/blend_subs.py reads this
    print(f'wrote {a.out} ({len(sub)} rows) in {(time.time()-t0)/60:.1f} min; distribution {sub.pred_rank.value_counts().to_dict()}')


if __name__ == '__main__':
    main()
