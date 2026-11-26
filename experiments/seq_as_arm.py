"""The move-sequence Transformer as a pipeline of its own: its out-of-fold per-game outputs (runs/<name>/oof.npz) written in the layout of a
stack_cv.py run (runs/cv_SEQ_<name>/oof.npz with probs in the key order of runs/cv_ABa0_v5, meta.json with the fold priors), so that
experiments/blend_cv.py --arms seqarm can train question models on its pooled evidence and blend the question probabilities with the stackers.
  python experiments/seq_as_arm.py seq1 [more run names]"""
import sys, os, json
import numpy as np
z0 = np.load('runs/cv_ABa0_v5/oof.npz'); key0 = z0['key'].astype(int)
for name in sys.argv[1:]:
    z = np.load(f'runs/{name}/oof.npz'); assert z['done'].all(), f'{name}: folds missing'; pos = {int(k): i for i, k in enumerate(z['key'].tolist())}; idx = np.array([pos[int(k)] for k in key0])
    L = z['logits'][idx]; P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True); y = z['label'][idx].astype(int); fold = z['fold'][idx]
    assert (y == z0['label']).all() and (fold == z0['fold']).all(), 'labels or folds differ from the stackers'
    pri = {str(f): (np.bincount(y[fold != f], minlength=10) / (fold != f).sum()).tolist() for f in range(int(fold.max()) + 1)}
    out = f'runs/cv_SEQ_{name}'; os.makedirs(out, exist_ok=True); np.savez(out + '/oof.npz', key=z0['key'], probs=P, label=z0['label'], player=z0['player'], fold=z0['fold'])
    json.dump({'fold_priors': pri, 'source': f'runs/{name}/oof.npz'}, open(out + '/meta.json', 'w'))
    print(f'{out}: single-game acc {(P.argmax(1) == y).mean():.4f} logloss {-np.log(P[np.arange(len(y)), y] + 1e-9).mean():.4f}', flush=True)
