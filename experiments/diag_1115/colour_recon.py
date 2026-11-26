"""Report correction 2026-11-15 (workflow angle "rank-ladder"): how much of a colour-class relation can be reconstructed from the training set?
Rated even games on Yugen no Ma choose colours by nigiri; the organisers sampled every class to 50,000 Black + 50,000 White games. If the even games of a class
were colour-symmetric before that sampling, the population White share of class c is 1 - s_c (s_c = White share of the class's even games in the training set)."""
import numpy as np
import os
g = np.load(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data_proc/v11/games.npz')); lab = g['label'].astype(int); col = g['color'].astype(int); hd = g['hd'].astype(int); L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
npl = np.array([len(np.unique(g['player'][lab == c])) for c in range(10)])
for nm, m in (('HD0', hd == 0), ('HD<=1', hd <= 1)):
    s = np.array([col[m & (lab == c)].mean() for c in range(10)]); print(nm, 'White share by class:', {L[c]: round(float(s[c]), 3) for c in range(10)})
    for wn, w in (('classes weighted equally', np.ones(10)), ('classes weighted by their number of players', npl)):
        pw, pb = w * (1 - s), w * s; print(f'   {wn}: E[class | White] - E[class | Black] = {(pw * np.arange(10)).sum() / pw.sum() - (pb * np.arange(10)).sum() / pb.sum():+.3f}')
