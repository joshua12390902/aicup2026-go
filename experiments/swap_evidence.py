"""E17: first-level class probabilities of the role-swapped rows (experiments/swap_table.py). The stacker RUN (trained on ordinary rows,
no CNN features) scores every swapped row with the model of the labelled player's own fold, so the result is out-of-fold for that player.
  python experiments/swap_evidence.py runs/cv_ABC3n0 A B_val B_tr C1 C2 C3     -> RUN/oof_swap.npz (key, probs, fold, label) + diagnostics"""
import os, sys, json
import numpy as np, pandas as pd, lightgbm as lgb
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
run, tabs = sys.argv[1], sys.argv[2:]
M = json.load(open(f'{run}/meta.json')); feats = M['features']; z = np.load(f'{run}/oof.npz'); key = z['key'].astype(int); fold = z['fold']; lab = z['label'].astype(int)
S = pd.concat([pd.read_pickle(f'data_proc/kata_games{t}_swap.pkl') for t in tabs]).drop_duplicates('key').set_index('key').loc[key].reset_index()
assert not [c for c in feats if c not in S.columns], [c for c in feats if c not in S.columns][:5]
X = S[feats].values.astype(np.float32); P = np.zeros((len(S), 10))
for f in range(M['folds']):
    m = fold == f; bs = [lgb.Booster(model_file=f'{run}/model_f{f}_s{s}.txt') for s in range(M['seeds'])]; P[m] = np.mean([b.predict(X[m], num_threads=32) for b in bs], 0)
np.savez(f'{run}/oof_swap.npz', key=key, probs=P.astype(np.float32), fold=fold, label=lab)
hd = S['hd'].values; e = P @ np.arange(10); e0 = z['probs'] @ np.arange(10); acc = lambda p, m: (p[m].argmax(1) == lab[m]).mean()
print(f'{run}: {len(S)} swapped rows; even games {int((hd == 0).sum())}')
print('single-game accuracy on even games: ordinary rows (OOF, both sides) %.4f | swapped rows (opponent as the player) %.4f' % (acc(z['probs'], hd == 0), acc(P, hd == 0)))
for c in ('ABC3o0',):
    if os.path.exists(f'runs/cv_{c}/oof.npz'):
        zo = np.load(f'runs/cv_{c}/oof.npz'); assert (zo['key'].astype(int) == key).all(); print('  70-feature opponent channel %s: %.4f ; logloss opp %.4f swap %.4f' % (c, acc(zo['probs'], hd == 0), -np.log(zo['probs'][hd == 0, lab[hd == 0]] + 1e-9).mean(), -np.log(P[hd == 0, lab[hd == 0]] + 1e-9).mean()))
        g = S['o_postmean_exp_rank'].values - S['t_postmean_exp_rank'].values   # labelled player minus opponent (swapped table: o_ = labelled player)
        for lo, hi in ((-99, -3), (-3, -1.5), (-1.5, 1.5), (1.5, 3), (3, 99)):
            m = (hd == 0) & (g > lo) & (g <= hi); eo = zo['probs'] @ np.arange(10)
            print(f'  player - opponent level in ({lo},{hi}]: games {m.sum():6d} | acc ordinary {acc(z["probs"], m):.3f} opp-channel {acc(zo["probs"], m):.3f} swap {acc(P, m):.3f} | mean E - label: ordinary {(e0[m] - lab[m]).mean():+.2f} opp {(eo[m] - lab[m]).mean():+.2f} swap {(e[m] - lab[m]).mean():+.2f}')
