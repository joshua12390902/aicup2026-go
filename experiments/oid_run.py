"""E29: turn an opponent-identity file (experiments/idnet.py or the naive-Bayes version) into a pseudo first-level run that experiments/qset_big.py can read as an extra
evidence channel (XCH=...): runs/cv_AB<GROUP>oid<TAG><K>/oof.npz with the rows, players, labels and folds of runs/cv_AB<GROUP>d<K>_v5 and probs = class posterior of the
identified OPPONENT (mixed with the class shares by EPS so that a wrong identification is never a certainty; games without the channel get the class shares), and
meta.json with fold_priors = class shares, so that the evidence is log(probs) - log(shares).
  python experiments/oid_run.py OIDFILE TAG GROUP [K=0] [EPS=0.05]"""
import json, os, sys
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); f, tag, grp = sys.argv[1], sys.argv[2], sys.argv[3]; K = int(sys.argv[4]) if len(sys.argv) > 4 else 0; eps = float(sys.argv[5]) if len(sys.argv) > 5 else 0.05
o = np.load(f); z = np.load(f'runs/cv_AB{grp}d{K}_v5/oof.npz'); key = z['key'].astype(np.int64); base = o['base'].astype(np.float64); pos = np.full(int(max(key.max(), o['idx'].max())) + 1, -1); pos[o['idx']] = np.arange(len(o['idx']))
r = pos[key]; P = np.tile(base, (len(key), 1)); has = r >= 0; p = o['train'][r[has], :10].astype(np.float64); filled = p.sum(1) > .5; p = np.where(filled[:, None], (1 - eps) * p / np.maximum(p.sum(1, keepdims=True), 1e-9) + eps * base, base); P[has] = p
d = f'runs/cv_AB{grp}oid{tag}{K}'; os.makedirs(d, exist_ok=True); np.savez(f'{d}/oof.npz', key=z['key'], player=z['player'], label=z['label'], fold=z['fold'], probs=P)
json.dump({'fold_priors': {str(k): base.tolist() for k in range(5)}, 'source': f, 'eps': eps, 'note': 'opponent-identity channel (E29); not a stacker'}, open(f'{d}/meta.json', 'w'))
y = z['label'].astype(int); m = has.copy(); m[has] = filled; conf = np.zeros(len(key)); conf[has] = o['train'][r[has], 10]
print(f'{d}: {len(key)} rows, channel present for {m.mean():.3f}; argmax = own label {np.mean(P[m].argmax(1) == y[m]):.3f}; confident (largest player posterior > .9) {np.mean(conf[m] > .9):.3f} of rows -> argmax = own label {np.mean(P[m & (conf > .9)].argmax(1) == y[m & (conf > .9)]):.3f}')
