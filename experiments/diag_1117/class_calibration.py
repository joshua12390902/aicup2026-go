"""Per-class calibration of the harness posterior (d1q form, three single-colour evaluations pooled) and the cost of a wrong class prior (2026-11-17).
  python -I experiments/diag_1117/class_calibration.py [XTAG]        (default oid_m12r)
Prints, per class, the label frequency, the mean posterior and the share of answers; reliability tables of P(A), P(1D), P(2D); and the score of the
natural-prior and uniform-prior decisions when the questions are weighted as they are (labels proportional to the players) or to equal classes.
Information only: the decision prior was fixed on 2026-11-07 (natural) and no test statistic is used here."""
import sys
import numpy as np
sys.path.insert(0, 'src')
from common import decide
XT = sys.argv[1] if len(sys.argv) > 1 else 'oid_m12r'; O = 'data_proc/exp/qbig'; fam = lambda n, t, suf: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2; P = []; Y = []
for tp, seed, K in (('D2', 0, 0), ('D1', 0, 0), ('D2', 1, 1)):
    suf = f'k{K}_q{seed}esR{tp}'; q = np.load(f'{O}/q_{suf}.npz'); t = f'{tp}x{XT}'; P.append((fam('gbm', t, suf) + fam('set', t, suf)) / 2); Y.append(q['qy'])
P = np.concatenate(P); Y = np.concatenate(Y); N = len(Y); C = 'D C B A 1D 2D 3D 4D 5D 6D'.split(); a = decide(P); sc = lambda x: np.where(x == Y, 1, np.where(np.abs(x - Y) == 1, np.exp(-1), 0))
print(f'{XT}: {N} questions\nclass  label freq  mean posterior  answered')
for k in range(10): print(f'{C[k]:3s}    {np.mean(Y == k):.4f}      {P[:, k].mean():.4f}        {np.mean(a == k):.4f}')
for k in (3, 4, 5): print(f'reliability of P({C[k]}): ' + ' '.join(f'[{lo:.1f},{hi:.1f}) n {int(m.sum())} mean {P[m, k].mean():.3f} freq {np.mean(Y[m] == k):.3f} |' for lo, hi in ((0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .7), (.7, 1.01)) for m in [(P[:, k] >= lo) & (P[:, k] < hi)]))
w = 1 / np.bincount(Y, minlength=10)[Y]; w /= w.sum(); pri = np.bincount(Y, minlength=10) / N; Pu = P / pri; Pu /= Pu.sum(1, keepdims=True); au = decide(Pu)
print(f'score, questions as they are: natural-prior decisions {sc(a).mean():.4f}, uniform-prior decisions {sc(au).mean():.4f} | weighted to equal classes: natural {(w * sc(a)).sum():.4f}, uniform {(w * sc(au)).sum():.4f}')
