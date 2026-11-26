"""E29: merge the per-fold outputs of experiments/idnet2.py (TAG L EPOCHS FOLDS ONLYFOLD -> data_proc/exp/idnet/oid_<TAG>_f<k>.npz) into oid_<TAG>.npz
(same fields as a full run: every training game is scored by the network of its own game fold; test games by the mean over the folds).
  python experiments/idnet_merge.py TAG [FOLDS=5]"""
import sys, os
import numpy as np
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); tag = sys.argv[1]; K = int(sys.argv[2]) if len(sys.argv) > 2 else 5; D = 'data_proc/exp/idnet'
zs = [np.load(f'{D}/oid_{tag}_f{k}.npz') for k in range(K)]; z0 = zs[0]; fold = z0['fold']; out = {k: z0[k] for k in ('idx', 'test_key', 'base', 'fold', 'plab')}
if 'test_f' in z0.files: out['test_f'] = np.concatenate([z['test_f'] for z in zs]); out['temp'] = np.concatenate([np.atleast_1d(z['temp']) for z in zs])   # one test summary per network (idnet3.py)
for z in zs: assert (z['idx'] == z0['idx']).all() and (z['fold'] == fold).all() and (z['test_key'] == z0['test_key']).all()
for f in ('train', 'topi', 'topp'):
    a = np.zeros_like(z0[f])
    for k, z in enumerate(zs): a[fold == k] = z[f][fold == k]
    out[f] = a
out['test'] = np.mean([z['test'] for z in zs], 0); out['acc'] = np.concatenate([z['acc'] for z in zs])
# test top-5: union of the folds' candidates with their posteriors averaged over the folds (a player missing from a fold's top-5 counts as 0 there)
n = len(z0['test_key']); ti = np.zeros((n, 5), np.int32); tp = np.zeros((n, 5), np.float32)
for i in range(n):
    d = {}
    for z in zs:
        for j, p in zip(z['test_topi'][i], z['test_topp'][i]): d[int(j)] = d.get(int(j), 0.) + float(p) / K
    top = sorted(d.items(), key=lambda t: -t[1])[:5]; ti[i, :len(top)] = [t[0] for t in top]; tp[i, :len(top)] = [t[1] for t in top]
out['test_topi'] = ti; out['test_topp'] = tp; np.savez(f'{D}/oid_{tag}.npz', **out)
print(f'{D}/oid_{tag}.npz: {len(out["idx"])} training games, {n} test games; held-out top-1 per fold {np.round(out["acc"][:, 0], 3)} (mean {out["acc"][:, 0].mean():.3f}); largest player posterior mean: training opponent sides {out["train"][:, 10].mean():.3f}, test {out["test"][:, 10].mean():.3f}; share > .9: {np.mean(out["train"][:, 10] > .9):.3f} / {np.mean(out["test"][:, 10] > .9):.3f}')
