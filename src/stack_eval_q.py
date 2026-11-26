"""Evaluate a trained stacker on realistic pseudo-questions (5-20 games of one validation player) built from all
KataGo-analysed games of the validation players, and compare per-question aggregation rules.
Usage: python src/stack_eval_q.py --stack runs/stack_k8f_bal --table data_proc/kata_games8f.pkl data_proc/kata_games3f.pkl data_proc/kata_val8.pkl \
         --cnn data_proc/cnn_logits_v4_v11.npz data_proc/cnn_logits_v4_r3_v11.npz data_proc/cnn_logits_v4_val8.npz [--per-player 3] [--prior-correct]
Rules: mean_logp (current: product of experts), mean_prob, tempered mean_logp with exponent a on the number of games (sum_logp / n^a)."""
import argparse, json, os, sys
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, os.path.dirname(__file__))
from common import score_metric, decide, NUM_CLASSES
from stack import load_table
ROOT = os.path.join(os.path.dirname(__file__), '..')


def macro(pred, y):
    return float(np.mean([score_metric(pred[y == k], y[y == k]) for k in range(NUM_CLASSES) if (y == k).any()]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--stack', required=True); ap.add_argument('--table', nargs='+', required=True); ap.add_argument('--cnn', nargs='*', default=[])
    ap.add_argument('--per-player', type=int, default=3, help='questions sampled per validation player'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--prior-target', default='none', choices=['none', 'uniform', 'natural', 'em'], help='remove the train prior from each game, then add this prior once per question (none = current behaviour: prior counted n times)')
    ap.add_argument('--nmin', type=int, default=5); ap.add_argument('--nmax', type=int, default=20)
    ap.add_argument('--T', type=float, default=1.0, help='fixed temperature applied to the mean evidence (prior-once modes)')
    ap.add_argument('--fit-T', action='store_true', help='cv stackers: grid the temperature per question-size bucket on these questions and store T_by_n_val in meta.json')
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.stack, 'meta.json'))); feats = meta['features']
    df = load_table(a.cnn, a.table); split = np.load(os.path.join(ROOT, 'data_proc', 'split.npz'))
    df = df[df['player'].isin(set(split['val_players'].tolist()))].reset_index(drop=True)
    for c in feats:
        if c not in df: df[c] = np.nan
    models = sorted(f for f in os.listdir(a.stack) if f.startswith('model') and f.endswith('.txt'))
    P = np.mean([lgb.Booster(model_file=os.path.join(a.stack, m)).predict(df[feats].values.astype(np.float32)) for m in models], 0)
    logp = np.log(P + 1e-9)
    y = df['label'].values.astype(int); groups = df['player'].values
    if meta.get('fold_priors'): prior_tr = np.mean([np.asarray(v) for v in meta['fold_priors'].values()], 0)  # cv stacker
    else: prior_tr = np.asarray(meta.get('train_prior') or np.bincount(load_table([], meta['table'])['label'].values.astype(int), minlength=NUM_CLASSES) / 1.0)
    prior_tr = prior_tr / prior_tr.sum()
    if a.prior_target != 'none': logp = logp - np.log(prior_tr)  # per-game evidence without the train prior
    print(f'val games {len(df)} from {len(np.unique(groups))} players; games per player: {pd.Series(groups).value_counts().value_counts().sort_index().to_dict()}')
    print(f'single-game accuracy {(P.argmax(1) == y).mean():.4f}  metric {score_metric(P.argmax(1), y):.4f}')
    rng = np.random.default_rng(a.seed); Q = []  # (indices, label)
    for p in np.unique(groups):
        gi = np.flatnonzero(groups == p)
        for _ in range(a.per_player):
            n = min(int(rng.integers(a.nmin, a.nmax + 1)), len(gi)); Q.append((rng.choice(gi, n, replace=False), y[gi[0]]))
    qy = np.array([l for _, l in Q]); qn = np.array([len(i) for i, _ in Q])
    print(f'{len(Q)} questions, games per question mean {qn.mean():.1f} (min {qn.min()}, max {qn.max()})')
    add = np.zeros(NUM_CLASSES)
    if a.prior_target == 'natural':  # label distribution of the questions (an oracle for the test; use em there)
        add = np.log(np.bincount(qy, minlength=NUM_CLASSES) / len(qy) + 1e-9)
    elif a.prior_target == 'em':  # Saerens et al. 2002: estimate the question prior from the predictions themselves, shrink halfway to uniform
        Z0 = np.stack([logp[i].mean(0) for i, _ in Q]); q0 = np.exp(Z0 - Z0.max(1, keepdims=True)); q0 /= q0.sum(1, keepdims=True)  # posteriors under a uniform prior
        pi = np.full(NUM_CLASSES, 1 / NUM_CLASSES)
        for _ in range(100):
            w = q0 * pi; w /= w.sum(1, keepdims=True); pi_new = w.mean(0)
            if np.abs(pi_new - pi).max() < 1e-6: break
            pi = pi_new
        pi = 0.5 * pi + 0.5 / NUM_CLASSES; add = np.log(pi); print('EM-estimated question prior (shrunk):', pi.round(3).tolist(), '| true:', (np.bincount(qy, minlength=NUM_CLASSES) / len(qy)).round(3).tolist())
    print('train prior:', prior_tr.round(3).tolist(), '| prior target:', a.prior_target)
    rules = {'mean_logp': lambda L, Pp: L.mean(0) / a.T, 'mean_prob': lambda L, Pp: np.log(Pp.mean(0) + 1e-9), 'median_logp': lambda L, Pp: np.median(L, 0),
             'sum_logp/n^0.5': lambda L, Pp: L.sum(0) / len(L) ** 0.5, 'sum_logp/n^0.75': lambda L, Pp: L.sum(0) / len(L) ** 0.75,
             'trimmed_mean_logp': lambda L, Pp: np.sort(L, 0)[max(1, len(L) // 10):len(L) - max(1, len(L) // 10)].mean(0) if len(L) >= 4 else L.mean(0)}
    for name, f in rules.items():
        Z = np.stack([f(logp[i], P[i]) for i, _ in Q]) + add; q = np.exp(Z - Z.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
        dc, am = decide(q), q.argmax(1)
        line = f'{name:20s} decide micro {score_metric(dc, qy):.4f} macro {macro(dc, qy):.4f} | argmax micro {score_metric(am, qy):.4f} macro {macro(am, qy):.4f}'
        if name == 'mean_logp':
            for lo, hi in ((5, 8), (9, 12), (13, 16), (17, 20)):
                m = (qn >= lo) & (qn <= hi); line += f' | n{lo}-{hi}: {score_metric(dc[m], qy[m]):.3f}' if m.any() else ''
        print(line)
    if meta.get('lr') and a.prior_target != 'none':  # player-level LR of the cv stacker (evidence = logp with the train prior removed)
        lr = meta['lr']; rows = []
        for i, _ in Q:
            E = logp[i]; n = len(E); m = E.mean(0); sdv = E.std(0) if n > 1 else np.zeros(NUM_CLASSES)
            x = (np.concatenate([m, m * n, sdv, [np.log(n)]]) - np.asarray(lr['mu'])) / np.asarray(lr['sd'])
            rows.append(np.asarray(lr['coef']) @ x + np.asarray(lr['intercept']) - np.log(np.asarray(meta['prior_natural_players'])) + add)
        ql = np.stack(rows); ql = np.exp(ql - ql.max(1, keepdims=True)); ql /= ql.sum(1, keepdims=True); dc = decide(ql); q_lr = ql
        line = f'{"player_LR":20s} decide micro {score_metric(dc, qy):.4f} macro {macro(dc, qy):.4f} | argmax micro {score_metric(ql.argmax(1), qy):.4f} macro {macro(ql.argmax(1), qy):.4f}'
        for lo, hi in ((5, 8), (9, 12), (13, 16), (17, 20)):
            m_ = (qn >= lo) & (qn <= hi); line += f' | n{lo}-{hi}: {score_metric(dc[m_], qy[m_]):.3f}' if m_.any() else ''
        print(line)
    if a.fit_T and a.prior_target != 'none':
        Ze = np.stack([logp[i].mean(0) for i, _ in Q]); T_val = {}
        print('temperature per question-size bucket (decide, with the chosen target prior):')
        for lo, hi in ((1, 3), (4, 5), (6, 8), (9, 12), (13, 16), (17, 20)):
            m_ = (qn >= lo) & (qn <= hi)
            if m_.sum() < 50: continue
            best = (-1, 1.0)
            for t in np.linspace(0.2, 2.0, 37):
                z = Ze[m_] / t + add; q_ = np.exp(z - z.max(1, keepdims=True)); q_ /= q_.sum(1, keepdims=True); sc = score_metric(decide(q_), qy[m_])
                if sc > best[0]: best = (sc, float(t))
            T_val[int(round(qn[m_].mean()))] = best[1]; print(f'  n {lo}-{hi}: #q {m_.sum():<5d} best T {best[1]:.2f} score {best[0]:.4f} (T=1: {score_metric(decide(np.exp(Ze[m_] + add - (Ze[m_] + add).max(1, keepdims=True)) / np.exp(Ze[m_] + add - (Ze[m_] + add).max(1, keepdims=True)).sum(1, keepdims=True)), qy[m_]):.4f})')
        meta['T_by_n_val'] = T_val; json.dump(meta, open(os.path.join(a.stack, 'meta.json'), 'w'), indent=1); print('stored T_by_n_val', T_val)
    Z = np.stack([logp[i].mean(0) / a.T for i, _ in Q]) + add; q = np.exp(Z - Z.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), int)
    for t, p in zip(qy, decide(q)): cm[t, p] += 1
    print('confusion (mean_logp, decide; rows=true D..6D):'); print(cm)
    out = os.path.join(a.stack, f'val_q_probs_{a.prior_target}_T{a.T}_seed{a.seed}.npz'); np.savez(out, probs=q, y=qy, n=qn, probs_lr=q_lr if meta.get('lr') and a.prior_target != 'none' else q); print('saved', out)


if __name__ == '__main__':
    main()
