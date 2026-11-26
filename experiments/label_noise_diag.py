"""E05 diagnostic (H4): where do the question-level errors sit? Per player of the big evaluation (15,648 questions, C3 caches of
experiments/qset_big.py, seed 0, pipeline 0, mode e): activity = number of the player's games in the full 1M-game training file
(all games, and games with handicap <= 1), label, out-of-fold posterior of the production form (GBM + set, 0.5/0.5).
Reports, by activity bin x label: question score, exact rate, mean posterior mass on the label, mean expected rank - label, and the
share of players whose posterior mode is >= 2 ranks from the label ("inconsistent"). Diagnostic only: nothing is changed.
  python experiments/label_noise_diag.py [TAG=C3]"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from common import decide, LEVELS
from agg_compare import scores
TAG = sys.argv[1] if len(sys.argv) > 1 else 'C3'; O = 'data_proc/exp/qbig'
q = np.load(f'{O}/q_k0_q0e.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']
ld = lambda n: np.load(f'{O}/{n}_{"" if TAG == "C3" else TAG}k0_q0e.npy')
P = (ld('gbm') + ld('gbmN') + ld('set') + ld('setN')) / 4; S = scores(decide(P), qy); E = P @ np.arange(10)
z = np.load('data_proc/v11/games.npz'); pl, hd = z['player'], z['hd']
act_all = np.bincount(pl, minlength=pl.max() + 1); act_hd1 = np.bincount(pl[hd <= 1], minlength=pl.max() + 1)
pp = np.unique(qp); pid = {p: np.flatnonzero(qp == p) for p in pp}
py = np.array([qy[pid[p][0]] for p in pp]); pa = act_hd1[pp]; pS = np.array([S[pid[p]].mean() for p in pp]); pE = np.array([E[pid[p]].mean() for p in pp])
pmass = np.array([P[pid[p], qy[pid[p]]].mean() for p in pp]); pmode = np.array([np.bincount(P[pid[p]].argmax(1), minlength=10).argmax() for p in pp])
bins = [(0, 24), (25, 49), (50, 99), (100, 199), (200, 10 ** 6)]
print(f'{len(pp)} players, {len(qy)} questions ({TAG}); activity = games with HD <= 1 in the 1M-game file (all games per player: median {np.median(act_all[pp]):.0f})')
print('activity      n_players  score  exact  mass_y  E-y     |mode-y|>=2   label mix (D..6D %)')
for lo, hi in bins:
    m = (pa >= lo) & (pa <= hi)
    if m.sum() == 0: continue
    mix = ' '.join(f'{v:2.0f}' for v in 100 * np.bincount(py[m], minlength=10) / m.sum())
    print(f'{lo:4d}-{hi if hi < 10 ** 6 else "":<6} {m.sum():8d}  {pS[m].mean():.4f} {(pmode[m] == py[m]).mean():.3f}  {pmass[m].mean():.3f}  {(pE[m] - py[m]).mean():+.2f}   {(np.abs(pmode[m] - py[m]) >= 2).mean():.3f}   {mix}')
print('\nby label (all activities): score / exact / E-y / inconsistent share / mean activity')
for k in range(10):
    m = py == k; print(f'  {LEVELS[k]:3s} {m.sum():5d}  {pS[m].mean():.4f}  {(pmode[m] == py[m]).mean():.3f}  {(pE[m] - py[m]).mean():+.2f}  {(np.abs(pmode[m] - py[m]) >= 2).mean():.3f}  {pa[m].mean():6.1f}')
print('\nlabel x activity: inconsistent share (|mode - y| >= 2)')
print('      ' + ' '.join(f'{lo:>9d}' for lo, _ in bins))
for k in range(10):
    print(f'  {LEVELS[k]:3s} ' + ' '.join(f'{(np.abs(pmode[(py == k) & (pa >= lo) & (pa <= hi)] - k) >= 2).mean():9.3f}' if ((py == k) & (pa >= lo) & (pa <= hi)).sum() >= 20 else f'{"-":>9s}' for lo, hi in bins))
for name, inc in (('|mode - y| >= 2', np.abs(pmode - py) >= 2), ('|E - y| >= 1.5 (decoder-free)', np.abs(pE - py) >= 1.5)):
    print(f'\ninconsistent players ({name}): {inc.sum()} ({inc.mean():.3f}); their questions score {pS[inc].mean():.4f} vs {pS[~inc].mean():.4f}; share of total score loss (1 - score) from them: {(1 - pS[inc]).sum() / (1 - pS).sum():.3f}')
    print('  by label (E - y, n): ' + ', '.join(f'{LEVELS[k]} {(pE[inc & (py == k)] - k).mean():+.2f} ({int((inc & (py == k)).sum())})' for k in range(10) if (inc & (py == k)).sum() >= 10))
    print('  by activity (share): ' + ', '.join(f'{lo}-{hi if hi < 10 ** 6 else ""} {inc[(pa >= lo) & (pa <= hi)].mean():.3f}' for lo, hi in bins))
A = decide(P); print('\nanswer distribution vs label distribution (% of questions):')
print('  label  ' + ' '.join(f'{100 * v / len(qy):5.1f}' for v in np.bincount(qy, minlength=10))); print('  answer ' + ' '.join(f'{100 * v / len(qy):5.1f}' for v in np.bincount(A, minlength=10)))
print('  argmax ' + ' '.join(f'{100 * v / len(qy):5.1f}' for v in np.bincount(P.argmax(1), minlength=10)))
