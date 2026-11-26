"""Merge single-seed stackers (stack_cv.py --seed-start k) into one directory, as predict_stack.py expects: all model_f*_s*.txt, out-of-fold probabilities averaged.
  python experiments/merge_seeds.py runs/cv_OUT runs/cv_seed0 runs/cv_seed1 ...
Each fold is still predicted only by models that did not see it, so the merged oof.npz stays out-of-fold."""
import sys, os, json, shutil, glob, re
import numpy as np
out, dirs = sys.argv[1], sys.argv[2:]; os.makedirs(out, exist_ok=True)
Z = [np.load(d + '/oof.npz') for d in dirs]; M = [json.load(open(d + '/meta.json')) for d in dirs]
for z, m in zip(Z, M):
    assert (z['key'] == Z[0]['key']).all() and (z['fold'] == Z[0]['fold']).all() and m['features'] == M[0]['features'] and m['seeds'] == 1
for k, d in enumerate(dirs):
    for f in glob.glob(d + '/model_f*_s0.txt'): shutil.copy(f, os.path.join(out, re.sub(r'_s0\.txt$', f'_s{k}.txt', os.path.basename(f))))
meta = dict(M[0]); meta['seeds'] = len(dirs); meta['merged_from'] = dirs
meta['fold_priors'] = {f: np.mean([m['fold_priors'][f] for m in M], 0).tolist() for f in M[0]['fold_priors']}
json.dump(meta, open(out + '/meta.json', 'w'), indent=1); shutil.copy(dirs[0] + '/folds.csv', out)
P = np.mean([z['probs'] for z in Z], 0)
np.savez(out + '/oof.npz', key=Z[0]['key'], probs=P, label=Z[0]['label'], player=Z[0]['player'], fold=Z[0]['fold'])
print(out, len(dirs), 'seeds, single-game acc', round(float((P.argmax(1) == Z[0]['label']).mean()), 4), flush=True)
