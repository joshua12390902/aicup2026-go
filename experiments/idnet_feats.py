"""E29: opponent-identity features from saved identity networks (weights data_proc/exp/idnet/<TAG>_fold<k>.pt of experiments/idnet.py / idnet2.py / idnet3.py),
without the EM player prior of idnet2.py (2026-11-15: on the same games the prior costs the channel about 10% of its per-game information; temperature and richer
summaries make no difference - experiments/diag_1115/feat_design.py).  Several tags = an ensemble: the player posteriors of the networks of the same game fold are
averaged, for training rows and for test rows alike.
Per game: class posterior of the identified player (10), largest player posterior, normalised entropy; the 5 most likely players and their posteriors.
Training games: the opponent side, scored by the network(s) of the game's own fold (which never saw the game), the storing player excluded.
Test games: test_f = one summary per fold (the feature distribution of the training rows); test = summary of the mean posterior over all networks.
  python experiments/idnet_feats.py OUTTAG TAG[,TAG2...] [TEMP=1.25] [FOLDS=0,1,2,3,4]     -> data_proc/exp/idnet/oid_<OUTTAG>.npz
The architecture of a tag is read from <TAG>_spec.json (idnet3.py); without it: TAG:D:LAYERS, default 256:4 (idnet.py / idnet2.py layout)."""
import os, sys, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from idnet_lib import load_games, test_rows, Net, player_probs, score_sides, summarise, player_folds, O, K
OUTTAG = sys.argv[1]; TEMP = float(sys.argv[3]) if len(sys.argv) > 3 else 1.25; FOLDS = [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0,1,2,3,4').split(',')]; dev = 'cuda'; t0 = time.time(); SPECS = []
for t in sys.argv[2].split(','):
    tag = t.split(':')[0]; sp = f'{O}/{tag}_spec.json'
    if os.path.exists(sp): c = json.load(open(sp)); SPECS.append((tag, dict(L=c['L'], D=c['D'], NL=c['NL'], cproto=c['cproto'], sub=c['sub'], ctx=c.get('ctx', 0), aux=c.get('aux', 0)), c.get('scale', 30.)))
    else: a = (t.split(':') + ['256', '4'])[:3]; SPECS.append((tag, dict(L=40, D=int(a[1]), NL=int(a[2]), cproto=0, sub=1), 30.))
assert len({c['L'] for _, c, _ in SPECS}) == 1 and len({s_ for _, _, s_ in SPECS}) == 1; L = SPECS[0][1]['L']; S_ = SPECS[0][2]
A = load_games(L); SEQ, pl, col, fold, NP, onehot, idx = A['SEQ'], A['pl'], A['col'], A['fold'], A['NP'], A['onehot'], A['idx']; G = len(idx); TX, TC, keys = test_rows(L)
FM = None
if os.environ.get('MASK_SAME_FOLD') == '1':   # control for ID_FOLD=player (idnet3.py): same networks, but a training row cannot be matched to a player of the storing player's own PLAYER fold
    pf_ = player_folds(pl.cpu().numpy(), NP); FM = torch.tensor(np.where(pf_[None, :] == np.arange(5)[:, None], -1e9, 0.).astype(np.float32), device=dev); rowf = torch.tensor(pf_[pl.cpu().numpy()], device=dev); print('MASK_SAME_FOLD: candidates of the storing player\'s own player fold are excluded for the training rows', flush=True)
TRAIN = np.zeros((G, 12), np.float32); TOPI = np.zeros((G, 5), np.int32); TOPP = np.zeros((G, 5), np.float32); PT = torch.zeros((len(keys), NP), device=dev); acc = []; TESTF = []; TTI = []; TTP = []
for k in FOLDS:
    ms = []
    for tag, c, _ in SPECS:
        m = Net(NP, **c).to(dev); m.load_state_dict(torch.load(f'{O}/{tag}_fold{k}.pt', map_location=dev, weights_only=True)); ms.append(m)   # our own state dicts (tensors only)
    te = torch.nonzero(fold == k)[:, 0]; ten = te.cpu().numpy(); r = score_sides(ms, SEQ[te], col[te], onehot, y=pl[te], temp=TEMP, scale=S_); acc.append((r['top1'], r['nll']))
    r2 = score_sides(ms, SEQ[te], 1 - col[te], onehot, excl=pl[te], temp=TEMP, scale=S_, fmask=None if FM is None else (FM, rowf[te])); TRAIN[ten] = r2['summ']; TOPI[ten] = r2['topi']; TOPP[ten] = r2['topp']
    Pq = player_probs(ms, TX, TC, temp=TEMP, scale=S_); TESTF.append(summarise(Pq, onehot)); tq_ = Pq.topk(5, 1); TTI.append(tq_.indices.cpu().numpy().astype(np.int32)); TTP.append(tq_.values.cpu().numpy()); PT += Pq / len(FOLDS); del Pq; print(f'fold {k}: {len(ms)} network(s); unseen target sides top-1 {r["top1"]:.3f} NLL {r["nll"]:.3f}  ({time.time() - t0:.0f}s)', flush=True); del ms
tt = PT.topk(5, 1); name = f'{O}/oid_{OUTTAG}{"" if len(FOLDS) == K else "_f" + "".join(map(str, FOLDS))}.npz'; TEST = summarise(PT, onehot)
np.savez(name, idx=idx, train=TRAIN, test=TEST, test_f=np.stack(TESTF), test_topi_f=np.stack(TTI), test_topp_f=np.stack(TTP), test_key=keys, base=np.bincount(A['plab'], minlength=10) / NP, fold=fold.cpu().numpy(), acc=np.array(acc), topi=TOPI, topp=TOPP, test_topi=tt.indices.cpu().numpy().astype(np.int32), test_topp=tt.values.cpu().numpy(), plab=A['plab'], temp=TEMP, specs=np.array([s_[0] for s_ in SPECS]))
m_ = np.isin(fold.cpu().numpy(), FOLDS); tf = np.stack(TESTF)
print(f'{name}: networks {[s_[0] for s_ in SPECS]}, temperature {TEMP}; mean unseen top-1 {np.mean([a[0] for a in acc]):.3f}; largest player posterior: training opponent sides mean {TRAIN[m_, 10].mean():.3f}, > .9 {np.mean(TRAIN[m_, 10] > .9):.3f} | test per network mean {tf[:, :, 10].mean():.3f}, > .9 {np.mean(tf[:, :, 10] > .9):.3f} | test, mean posterior of the networks: mean {TEST[:, 10].mean():.3f}, > .9 {np.mean(TEST[:, 10] > .9):.3f}')
