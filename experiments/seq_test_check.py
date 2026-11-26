"""Label-free sanity check of a move-sequence Transformer (src/seq_train.py fold models) on the TEST games: per-game confidence and class
histogram on test games against the held-out training fold, and agreement of its question answers with the submitted pipeline (blendUN).
A model that latched onto an artefact of how the training games were analysed would look different on the test games.
  python experiments/seq_test_check.py seqa_main3 [fold ...]"""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np, pandas as pd, torch
from seq_train import SeqRank, Data, predict
from common import decide
name = sys.argv[1]; folds = [int(x) for x in sys.argv[2:]] or [0]; dev = torch.device('cuda'); L = []
for f in folds:
    ck = torch.load(f'runs/{name}/fold{f}.pt', map_location='cpu', weights_only=False); a = ck['args']; cols = None
    if a.get('preset', 'all') != 'all':
        k = int(a['preset'][4:] or 0); prof = [] if k == 0 else sorted(set(np.round(np.linspace(0, 10, k)).astype(int).tolist())); cols = list(range(12)) + [12 + 11 * b + j for b in range(4) for j in prof]
    D = Data('data_proc/test_feats/seq.npz', dev, cols); m = SeqRank(ck['nf'], ck['ng'], a['d'], a['layers'], a['heads'], a['ff'], a['drop']).to(dev); m.load_state_dict(ck['model']); L.append(predict(m, D, np.arange(len(D.key)))); print(f'fold {f}: epoch {ck["epoch"]} weights, {len(D.key)} test games', flush=True)
L = np.mean(L, 0); lp = L - L.max(1, keepdims=True); lp = lp - np.log(np.exp(lp).sum(1, keepdims=True)); P = np.exp(lp); qid = np.array([str(k).split('#')[0] for k in D.key])
o = np.load(f'runs/{name}/oof.npz'); d = o['done']; Lo = o['logits'][d]; po = np.exp(Lo - Lo.max(1, keepdims=True)); po /= po.sum(1, keepdims=True); yo = o['label'][d]
print('single game, max probability (q10 q50 q90): held-out training fold', np.round(np.quantile(po.max(1), [.1, .5, .9]), 3).tolist(), ' TEST', np.round(np.quantile(P.max(1), [.1, .5, .9]), 3).tolist())
print('predicted class share: held-out training fold', np.round(np.bincount(po.argmax(1), minlength=10) / len(po), 3).tolist(), ' (true', np.round(np.bincount(yo, minlength=10) / len(yo), 3).tolist(), ')'); print('                       TEST games            ', np.round(np.bincount(P.argmax(1), minlength=10) / len(P), 3).tolist())
Zq = pd.DataFrame(lp).groupby(qid).mean(); Zs = [np.load(f'submission_{k}_probs.npz', allow_pickle=False) for k in ('rank', 'fixed', 'nsetR', 'nsetF')]; Q = pd.DataFrame(np.mean([z['probs'] for z in Zs], 0), index=Zs[0]['qid']).loc[Zq.index].values
a1 = Zq.values.argmax(1); a2 = decide(Q); diff = np.abs(a1 - a2); print(f'question answers against the submitted pipeline: same {np.mean(diff == 0):.3f}, adjacent {np.mean(diff == 1):.3f}, two or more apart {np.mean(diff >= 2):.3f}; question class histogram {np.bincount(a1, minlength=10).tolist()} against pipeline {np.bincount(a2, minlength=10).tolist()}')
pq = np.exp(Zq.values * 1.0); print('within-question agreement of single-game answers with the question answer:', round(float(np.mean(P.argmax(1) == pd.Series(a1, index=Zq.index).loc[qid].values)), 3), '(held-out fold: single-game accuracy', round(float((po.argmax(1) == yo).mean()), 3), ')')
np.savez(f'runs/{name}/test_logits.npz', key=D.key, logits=L)
