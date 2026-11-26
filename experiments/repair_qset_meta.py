"""2026-11-12 repair: src/fit_qset.py briefly (2026-11-11 23:12 - 2026-11-12 01:45) wrote the self-distillation weight under the meta key 'sd', which is the per-feature
std of the token normalisation; the duplicate key overwrote the array with a scalar in 40 meta files (D2: qsetI / qsetIN / qsetJ / qsetJN; D1 and C3: qsetJ / qsetJN).
The saved weights are fine (training used the in-memory arrays). This script recomputes the token matrix of each pipeline exactly as fit_qset.py does, checks that its
mean equals the stored 'mu' (so it is the same matrix), and writes the std back ('sd'); the scalar moves to 'sd_alpha'.     python experiments/repair_qset_meta.py"""
import glob, json, os, sys
import numpy as np, pandas as pd
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, 'src')
from stack_cv import pool_arrays
from qfeat import arrays
from qset import tokens
A = ['data_proc/kata_gamesA.pkl', 'data_proc/kata_gamesB_val.pkl', 'data_proc/kata_gamesB_tr.pkl']; T = {'C3': A + [f'data_proc/kata_games{t}.pkl' for t in ('C1', 'C2', 'C3')]}; T['D1'] = T['C3'] + ['data_proc/kata_gamesD1.pkl']; T['D2'] = T['D1'] + ['data_proc/kata_gamesD2.pkl']
n = 0
for g in ('D2', 'D1', 'C3'):
    tab = None
    for k in range(5):
        cv, ch = f'runs/cv_AB{g}d{k}_v5', f'runs/cv_AB{g}o{k}'; bad = [f for f in sorted(glob.glob(f'{cv}/qset*_meta.json')) if not isinstance(json.load(open(f)).get('sd'), list)]
        if not bad: continue
        def ev_of(c):
            z = np.load(os.path.join(c, 'oof.npz')); M = json.load(open(os.path.join(c, 'meta.json'))); pri = np.array([M['fold_priors'][str(i)] for i in range(5)]); return z, np.log(z['probs'] + 1e-9) - np.log(pri[z['fold']])
        z, ev = ev_of(cv); zc, evo = ev_of(ch); key = z['key'].astype(int); assert (zc['key'] == z['key']).all()
        if tab is None: tab = pd.concat([pd.read_pickle(t) for t in T[g]]).drop_duplicates('key').set_index('key')
        Tk = tab.loc[key].reset_index(); G = pool_arrays(Tk); Aq = arrays(Tk, z['probs'])
        for f in bad:
            m = json.load(open(f)); X = tokens(ev, evo, G, Aq, bool(m.get('info'))); mu, sd = X.mean(0), X.std(0)
            assert X.shape[1] == m['nfeat'] == len(m['mu']) and np.array_equal(np.asarray(m['mu'], np.float32), mu.astype(np.float32)), f'{f}: the recomputed token matrix is not the one of the training run'
            m['sd_alpha'] = m['sd']; m['sd'] = sd.tolist(); json.dump(m, open(f, 'w')); n += 1; print(f'repaired {f} (sd_alpha {m["sd_alpha"]})', flush=True)
print(n, 'meta files repaired')
