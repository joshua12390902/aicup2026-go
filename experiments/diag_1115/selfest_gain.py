"""Is the channel's SELF-ESTIMATED gain an honest predictor of the realised gain?  For every harness evaluation: the expected-score margin of the new answer over the
no-channel answer under the with-channel posterior (what experiments/make_blend_info.py prints for a production file as 'expected score difference under the new
posterior', and experiments/make_hyst.py as plain minus reference) against the realised score difference, overall and by margin bin. If the two agree in the harness,
the same statistic of the production file is an estimate of its gain on the test questions that needs no label.
  python selfest_gain.py XTAG [XTAG ...]"""
import os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
O = 'data_proc/exp/qbig'; K = 10; Dm = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]); S = np.where(Dm == 0, 1., np.where(Dm == 1, np.exp(-1), 0.))
for x in sys.argv[1:]:
    tot = []
    for tp, suf in (('D2', 'k0_q0esRD2'), ('D1', 'k0_q0esRD1'), ('D2', 'k1_q1esRD2')):
        q = np.load(f'{O}/q_{suf}.npz'); qy = q['qy']; fam = lambda n, t: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2
        pb = (fam('gbm', tp) + fam('set', tp)) / 2; px = (fam('gbm', tp + 'x' + x) + fam('set', tp + 'x' + x)) / 2; a, b = decide(px), decide(pb); n = np.arange(len(a)); ES = px @ S; EB = pb @ S
        mar = ES[n, a] - ES[n, b]; real = scores(a, qy) - scores(b, qy); ch = a != b
        tot.append((mar.mean(), real.mean(), ch.mean(), ES[n, a].mean(), scores(a, qy).mean(), EB[n, b].mean(), scores(b, qy).mean(), px.max(1).mean(), pb.max(1).mean(), mar[ch], real[ch]))
        print(f'{x} {tp} {suf}: self-estimated gain {mar.mean():+.4f} vs realised {real.mean():+.4f} | changed {ch.mean():.3f} | self-estimated level with channel {ES[n, a].mean():.4f} vs realised {scores(a, qy).mean():.4f}; without {EB[n, b].mean():.4f} vs {scores(b, qy).mean():.4f} | mean largest class probability {px.max(1).mean():.3f} / {pb.max(1).mean():.3f}')
    t = np.array([v[:9] for v in tot]).mean(0); m = np.concatenate([v[9] for v in tot]); rl = np.concatenate([v[10] for v in tot])
    print(f'{x} pooled: self-estimated gain {t[0]:+.4f} vs realised {t[1]:+.4f} (ratio realised / self-estimated {t[1] / t[0]:.2f}); changed {t[2]:.3f}; level with channel self {t[3]:.4f} realised {t[4]:.4f}; without self {t[5]:.4f} realised {t[6]:.4f}; largest class probability {t[7]:.3f} / {t[8]:.3f}')
    for lo, hi in ((0, .03), (.03, .05), (.05, .1), (.1, .2), (.2, .4), (.4, 1.01)):
        s = (m >= lo) & (m < hi); print(f'   margin [{lo:.2f}, {hi:.2f}): {s.mean():.3f} of the changes, mean margin {m[s].mean():+.3f}, realised per change {rl[s].mean():+.3f} +- {rl[s].std() / np.sqrt(s.sum()):.3f}')
