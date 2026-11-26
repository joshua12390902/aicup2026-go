"""E29 check 5 (answer to the workflow's forensics agent): are the OPPONENTS in the test games labelled training players?
(a) Single-game identification confidence under ONE network (heldout10_fold0: never saw the players with id % 10 == 0; game fold 0 unseen):
    in-set reference   = unseen target sides of member players
    out-of-set reference = target sides of never-seen players (candidates: members only)
    training opponent sides (fold 0 games stored under members) and TEST opponent sides.
    Mixture share q (in-set) by least squares on the confidence histogram.
(b) Label relation on the TEST set, without test labels: label of the confidently identified opponent vs the label OUR submission predicts for the question
    (submission_d1q.csv, built without any identity information). Training reference: the same statistic with the out-of-fold question-level prediction replaced by
    the true label blurred to the harness accuracy is not needed - we print the relation to the TRUE label in training and the relation expected if the test
    links were spurious (lookalikes of never-seen players: 0.185 exact / 0.446 within one)."""
import os, sys
import numpy as np, pandas as pd, torch
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0, 'experiments'); sys.path.insert(0, 'src')
from idnet_lib import load_games, test_rows, Net, player_probs
from common import LEVELS
A = load_games(40); SEQ, pl, col, fold, NP = A['SEQ'], A['pl'], A['col'], A['fold'], A['NP']; plab = A['plab']; dev = 'cuda'; TX, TC, keys = test_rows(40)
m = Net(NP).to(dev); m.load_state_dict(torch.load('data_proc/exp/idnet/heldout10_fold0.pt', map_location=dev, weights_only=True)); mask = torch.tensor(np.where(np.arange(NP) % 10 == 0, -1e9, 0.).astype(np.float32), device=dev)
@torch.no_grad()
def conf(x, c, excl=None, bs=4096):
    out = []; top = []
    for b in range(0, len(x), bs):
        with torch.autocast('cuda', dtype=torch.bfloat16): z = m.logits(m.emb(x[b:b + bs], c[b:b + bs]), c[b:b + bs])
        z = 30. * z.float() / 1.25 + mask[None]
        if excl is not None: z.scatter_(1, excl[b:b + bs, None], -1e9)
        P = torch.softmax(z, 1).max(1); out.append(P.values.cpu().numpy()); top.append(P.indices.cpu().numpy())
    return np.concatenate(out), np.concatenate(top)
m.eval(); member = (pl % 10) != 0; f0 = fold == 0
i_in = torch.nonzero(f0 & member)[:, 0]; i_out = torch.nonzero(~member)[:, 0]
c_in, _ = conf(SEQ[i_in], col[i_in]); c_out, _ = conf(SEQ[i_out], col[i_out]); c_tr, t_tr = conf(SEQ[i_in], 1 - col[i_in], excl=pl[i_in]); c_te, t_te = conf(TX, TC)
bins = np.r_[np.linspace(0, .9, 10), .95, .99, 1.0001]; H = lambda v: np.histogram(v, bins)[0] / len(v); h_in, h_out = H(c_in), H(c_out)
print('single-game largest player posterior (network heldout10, candidates = the 7,206 member players)')
for nm, v in (('in-set reference (member target sides, unseen games)', c_in), ('out-of-set reference (never-seen players)', c_out), ('training opponent sides', c_tr), ('TEST opponent sides', c_te)):
    h = H(v); X = np.c_[h_in - h_out]; q = float(np.linalg.lstsq(X, h - h_out, rcond=None)[0][0]); res = np.abs(q * h_in + (1 - q) * h_out - h).sum() / 2
    print(f'   {nm:55s} n {len(v):7d}: mean {v.mean():.3f}; > .5: {np.mean(v > .5):.3f}; > .9: {np.mean(v > .9):.3f}; > .99: {np.mean(v > .99):.3f} | in-set share q = {q:.3f} (fit residual {res:.3f})')
print('   (members are 90% of the players: a training opponent is a member with probability 0.9 x closure; the same factor applies to the test)')
# (b) label relation on the test set against our own prediction
pred = pd.read_csv('submission_d1q.csv').set_index('question_id').pred_rank; ix = {l: i for i, l in enumerate(LEVELS)}; qid = np.array([k.split('#')[0] for k in keys]); yp = np.array([ix[pred[q]] for q in qid])
tt = pd.read_pickle('data_proc/test_feats/test_table.pkl').set_index('key').loc[list(keys)]; hd_t = tt['hd'].values.astype(int); lab_tr = A['lab'][i_in.cpu().numpy()]; hd_tr = A['hd'][i_in.cpu().numpy()]
print('label of the identified opponent minus the label of the game\'s own player (even games):  training = TRUE label, test = label predicted by submission_d1q.csv')
for a, b in ((.9, 1.01), (.5, .9), (.2, .5), (0, .2)):
    s = (c_tr >= a) & (c_tr < b) & (hd_tr == 0); d = plab[t_tr[s]] - lab_tr[s]; s2 = (c_te >= a) & (c_te < b) & (hd_t == 0); d2 = plab[t_te[s2]] - yp[s2]
    print(f'   posterior [{a}, {b}): training {s.sum():6d} games: same {np.mean(d == 0):.3f} within one {np.mean(np.abs(d) <= 1):.3f} mean {d.mean():+.2f} | TEST {s2.sum():5d} games: same as predicted {np.mean(d2 == 0):.3f} within one {np.mean(np.abs(d2) <= 1):.3f} mean {d2.mean():+.2f}')
# what the training relation looks like when the true label is replaced by a prediction of the harness quality (exact 0.75, else +-1): simulate
r = np.random.default_rng(0); s = (c_tr >= .9) & (hd_tr == 0); y = lab_tr[s]; noise = np.where(r.random(len(y)) < .75, 0, r.choice([-1, 1], len(y))); yb = np.clip(y + noise, 0, 9); d = plab[t_tr[s]] - yb
print(f'   training, posterior >= .9, true label blurred to a 0.75-exact prediction: same {np.mean(d == 0):.3f} within one {np.mean(np.abs(d) <= 1):.3f}   <- what the TEST row should show if its links are as real as in training')
