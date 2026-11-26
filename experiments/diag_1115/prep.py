"""E29 preparation: for every training game with handicap <= 1, the first J moves of each colour (absolute coordinates), saved as OWN[game, colour, j]."""
import numpy as np, time
import os
t0 = time.time(); R = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'data_proc/v11'); g = np.load(f'{R}/games.npz'); mv = np.load(f'{R}/moves.npy', mmap_mode='r'); J = 12
ptr = g['move_ptr']; n = g['n_moves'].astype(np.int64); hd = g['hd']; ok = (hd <= 1) & (n >= 2 * J + 2); idx = np.flatnonzero(ok)
pos = ptr[idx][:, None] + np.arange(2 * J)[None, :]; M = np.asarray(mv)[pos.ravel()].reshape(len(idx), 2 * J)   # loads moves.npy once (440 MB)
OWN = np.stack([M[:, 0::2], M[:, 1::2]], 1).astype(np.int16)   # [games, colour (0 = Black), j]
np.savez('own.npz', idx=idx, OWN=OWN, label=g['label'][idx], player=g['player'][idx], color=g['color'][idx], hd=hd[idx], n_moves=g['n_moves'][idx])
print(OWN.shape, 'games with HD<=1:', len(idx), 'of', len(ok), '| max coord', OWN.max(), '| time', round(time.time() - t0, 1), 's')
print('Black first move top-5 share:', np.sort(np.bincount(OWN[:, 0, 0], minlength=361))[::-1][:5] / len(idx)); print('White first move top-5 share:', np.sort(np.bincount(OWN[:, 1, 0], minlength=361))[::-1][:5] / len(idx))
