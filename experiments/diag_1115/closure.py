"""How often is the anonymous opponent one of the 8,007 labelled players?  Confidence (largest player posterior) of the identity network on unseen games:
f_in = target sides (the player IS in the candidate set), f_out = target sides with the true player masked out (the player is NOT in the set).
Opponent sides are a mixture q f_in + (1 - q) f_out; q is fitted on the histogram of the confidence, for training opponent sides and for test opponent sides."""
import os, sys, math, numpy as np, torch, torch.nn as nn
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.argv = ['idnet.py', 't0', '40', '12', '5', '0']
src = open('experiments/idnet.py').read(); exec(src[:src.index('def run(tr, model):')]); exec(src[src.index('@torch.no_grad()'):src.index('TRAIN = np.zeros')])
model = Net().to(dev); model.load_state_dict(torch.load('data_proc/exp/idnet/t0_fold0.pt', map_location=dev, weights_only=True)); te = torch.nonzero(fold == 0)[:, 0]
c_in = player_probs(model, SEQ[te], col[te]).max(1).values.cpu().numpy(); c_out = player_probs(model, SEQ[te], col[te], excl=pl[te]).max(1).values.cpu().numpy()
c_opp = player_probs(model, SEQ[te], 1 - col[te], excl=pl[te]).max(1).values.cpu().numpy(); c_test = player_probs(model, TX, TC).max(1).values.cpu().numpy()
bins = np.array([0, .05, .1, .2, .3, .5, .7, .9, .97, 1.0001]); H = lambda v: np.histogram(v, bins)[0] / len(v); hi, ho = H(c_in), H(c_out)
print('confidence bins          ', ' '.join(f'{a:.2f}-{b:.2f}' for a, b in zip(bins[:-1], bins[1:])))
for nm, v in (('in set (target sides)', c_in), ('out of set (masked)', c_out), ('training opponent sides', c_opp), ('test opponent sides', c_test)): print(f'{nm:25s}', ' '.join(f'{x:9.3f}' for x in H(v)), f'| mean {v.mean():.3f}')
for nm, v in (('training opponent sides', c_opp), ('test opponent sides', c_test)):
    h = H(v); q = float(np.clip(((h - ho) * (hi - ho)).sum() / ((hi - ho) ** 2).sum(), 0, 1)); print(f'{nm}: fitted share of opponents inside the labelled set q = {q:.3f} (residual {np.abs(h - q * hi - (1 - q) * ho).max():.3f})')
cb = (col[te] == 0).cpu().numpy(); ob = ~cb
print('by colour of the side: in-set mean confidence Black', c_in[cb].mean().round(3), 'White', c_in[~cb].mean().round(3), '| opponent side Black', c_opp[ob].mean().round(3), 'White', c_opp[~ob].mean().round(3))
