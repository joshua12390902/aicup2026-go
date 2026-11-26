"""How much of a single game's KataGo features is NN-symmetry noise? Same games extracted repeatedly: R = random symmetry per NN eval (analysis.cfg),
F = same fixed symmetry for all nets of a position (nnRandomize=false + rotated board, kata_features --sym), K = per-move average of K symmetries.
Noise variance is compared with the within-rank variance of the feature, i.e. what the classifier has to see through anyway."""
import sys, os, pickle
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd
from stack_features import load_dir, game_row
S = sys.argv[1]; prof = ['15k','8k','6k','4k','3k','2k','1k','1d','3d','5d','7d']
D = {n: load_dir(f'{S}/{n}') for n in ['R1','R2','F0','F0b']+[f'F{i}' for i in range(1,8)]}
keys = sorted(set.intersection(*[set(d) for d in D.values()])); print(len(keys), 'games in all runs')
def table(gs): return pd.DataFrame([game_row(g, prof, True) for g in gs]).set_index('key')
def avg(names, k):
    g = dict(D[names[0]][k])
    for c in ('p_main','winrate','lead','p_human','ent_human','top1_human','ent_main','top1_main','score_std'):
        g[c] = np.mean([D[n][k][c] for n in names], 0)
    for c in ('rank_main','rank_human'):
        g[c] = np.mean([D[n][k][c].astype(float) for n in names], 0)
    return g
T = {n: table([D[n][k] for k in keys]) for n in D}
F = [f'F{i}' for i in range(8)]
T['K2'] = table([avg(F[:2],k) for k in keys]); T['K2b'] = table([avg(F[2:4],k) for k in keys]); T['K4'] = table([avg(F[:4],k) for k in keys]); T['K4b'] = table([avg(F[4:8],k) for k in keys])
ref = pd.read_pickle('data_proc/kata_gamesAx.pkl')
cols = [c for c in T['R1'].columns if c in ref.columns and c not in ('label','player','color','n_moves','hd','hd1','hd2p','hd_signed','e_target_last') and pd.api.types.is_numeric_dtype(ref[c])]
w = ref.groupby('label')[cols].var().mean()
def nv(a, b): return 0.5 * ((T[a][cols] - T[b][cols]) ** 2).mean()
pairs = [(F[i], F[j]) for i in range(8) for j in range(i+1, 8)]; vF = sum(nv(a,b) for a,b in pairs) / len(pairs)
out = pd.DataFrame({'R': nv('R1','R2')/w, 'F_same_sym': nv('F0','F0b')/w, 'F_diff_sym': vF/w, 'K2': nv('K2','K2b')/w, 'K4': nv('K4','K4b')/w})
def grp(c):
    for pat, g in (('lhd_','profile contrast'),('_best','best-profile share'),('mle','MLE rank'),('post','posterior'),('sur','surprisal'),('lh','lh mean/std'),('lp_','main log-p'),('top','main top-k'),('lrank','main rank'),('wl','winrate loss'),('ll','score loss')):
        if pat in c: return g
    return 'other'
out['g'] = [grp(c) for c in out.index]
print('noise variance / within-rank variance of a single-game feature (median per group)')
print(out.groupby('g')[['R','F_same_sym','F_diff_sym','K2','K4']].median().round(4).to_string())
ks = [c for c in ('t_postmean_exp_rank','t_post_exp_rank','x_mle','x_lhd_hiH','t_lhd_last_first','o_post_exp_rank','t_lhd_2k_3k','t_lhd_1d_1k','t_best2k','tend_best2k','topen_best3k','t_lp_mean','t_ll_mean','t_wl_mean','t_top3') if c in out.index]
print('\nkey features'); print(out.loc[ks, ['R','F_same_sym','F_diff_sym','K2','K4']].round(4).to_string())
k0 = keys[:64]; i1, i3 = prof.index('1d'), prof.index('3k')
def cn(g): lh = np.log(np.clip(g['p_human'],1e-6,1)); return lh[:,i1] - lh[:,i3]
a, b, c, d, e = (np.concatenate([cn(x(k)) for k in k0]) for x in (lambda k: D['R1'][k], lambda k: D['R2'][k], lambda k: D['F0'][k], lambda k: D['F1'][k], lambda k: avg(F, k)))
print(f'\nper-move contrast log p(1d) - log p(3k): SD across moves {np.nanstd(a):.4f}; between-run SD random/random {np.nanstd(a-b)/2**.5:.4f}; fixed s0/s1 {np.nanstd(c-d)/2**.5:.4f}; deviation from 8-avg: fixed {np.nanstd(c-e):.4f} random {np.nanstd(a-e):.4f}')
