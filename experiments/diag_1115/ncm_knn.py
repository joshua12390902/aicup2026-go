"""E29: can the identity network's EMBEDDINGS identify players better than its learned class weights, especially players with few games?
Fold-0 network <TAG>: embeddings of the training-fold target sides (gallery) and of the held-out target sides (queries).
  (a) learned class weights (the network's classifier)   (b) nearest class mean (prototype = mean gallery embedding of the player; per colour as well)
  (c) kNN: similarity-weighted vote of the k nearest gallery sides   (d) sums of (a) and (b) / (c) logits
Top-1 overall and by the number of training games of the player.   python ncm_knn.py [TAG=t2] """
import os, sys, json
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'experiments')); os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from idnet_lib import load_games, Net, O
TAG = sys.argv[1] if len(sys.argv) > 1 else 't2'; sp = f'{O}/{TAG}_spec.json'; cfg = json.load(open(sp)) if os.path.exists(sp) else dict(L=40, D=384 if TAG == 't2' else 256, NL=6 if TAG == 't2' else 4, cproto=0, sub=1)
A = load_games(40); SEQ, pl, col, fold, NP = A['SEQ'], A['pl'], A['col'], A['fold'], A['NP']; dev = 'cuda'; m = Net(NP, L=40, D=cfg['D'], NL=cfg['NL'], cproto=cfg.get('cproto', 0), sub=cfg.get('sub', 1)).to(dev); m.load_state_dict(torch.load(f'{O}/{TAG}_fold0.pt', map_location=dev, weights_only=True)); m.eval()
@torch.no_grad()
def embed(ii, bs=8192):
    out = []
    for b in range(0, len(ii), bs):
        j = ii[b:b + bs]
        with torch.autocast('cuda', dtype=torch.bfloat16): out.append(m.emb(SEQ[j], col[j]).float())
    return torch.cat(out)
tr = torch.nonzero(fold != 0)[:, 0]; te = torch.nonzero(fold == 0)[:, 0]; Eg = embed(tr); Eq = embed(te); yg = pl[tr]; yq = pl[te]; cg = col[tr]; cq = col[te]; ntr = torch.bincount(yg, minlength=NP)
W = torch.nn.functional.normalize(m.W.detach().float(), dim=1); S = 30.
def means(mask=None):
    M = torch.zeros(NP, Eg.shape[1], device=dev); idx_ = yg if mask is None else yg[mask]; M.index_add_(0, idx_, Eg if mask is None else Eg[mask]); return torch.nn.functional.normalize(M, dim=1)
Mall = means(); Mb = means(cg == 0); Mw = means(cg == 1)
@torch.no_grad()
def evaluate(fn, name, bs=4096):
    hit = []; 
    for b in range(0, len(te), bs): hit.append((fn(Eq[b:b + bs], cq[b:b + bs]).argmax(1) == yq[b:b + bs]).cpu().numpy())
    hit = np.concatenate(hit); n = ntr[yq].cpu().numpy(); print(f'   {name:58s} top-1 {hit.mean():.4f} | by training games <40: {hit[n < 40].mean():.3f}  40-100: {hit[(n >= 40) & (n < 100)].mean():.3f}  100-250: {hit[(n >= 100) & (n < 250)].mean():.3f}  >=250: {hit[n >= 250].mean():.3f}', flush=True); return hit
print(f'{TAG} fold 0: gallery {len(tr)} sides, queries {len(te)}; share of queries by training games <40 / 40-100 / 100-250 / >=250:', [round(float(x), 3) for x in (np.mean(ntr[yq].cpu().numpy() < 40), np.mean((ntr[yq].cpu().numpy() >= 40) & (ntr[yq].cpu().numpy() < 100)), np.mean((ntr[yq].cpu().numpy() >= 100) & (ntr[yq].cpu().numpy() < 250)), np.mean(ntr[yq].cpu().numpy() >= 250))])
lw = lambda e, c: S * e @ W.T
lm = lambda e, c: S * e @ Mall.T
lc = lambda e, c: S * torch.where((c == 0)[:, None], e @ Mb.T, e @ Mw.T)
evaluate(lw, '(a) learned class weights'); evaluate(lm, '(b) nearest class mean'); evaluate(lc, '(b2) nearest class mean of the same colour')
for a_ in (.5, 1., 2.): evaluate(lambda e, c: lw(e, c) + a_ * lc(e, c), f'(d) weights + {a_} x same-colour class mean')
# count prior correction: the classifier's implicit prior follows the number of stored games; subtract tau * log(count)
lcnt = torch.log(ntr.float().clamp(min=1))
for tau in (.25, .5, 1.): evaluate(lambda e, c: lw(e, c) - tau * lcnt[None], f'(e) weights - {tau} x log(stored games)')
def knn(e, c, k=20, w=30.):
    out = torch.zeros(len(e), NP, device=dev)
    for cc in (0, 1):
        mq = c == cc; mg = cg == cc
        if not mq.any(): continue
        s = e[mq] @ Eg[mg].T; t = s.topk(k, 1); o_ = torch.zeros(int(mq.sum()), NP, device=dev); o_.scatter_add_(1, yg[mg][t.indices], torch.exp(w * (t.values - 1))); out[mq] = o_
    return out
for k in (10, 50): evaluate(lambda e, c: knn(e, c, k), f'(c) kNN same colour, k={k}', bs=2048)
evaluate(lambda e, c: torch.softmax(lw(e, c) / 1.25, 1) + .5 * knn(e, c, 50) / knn(e, c, 50).sum(1, keepdim=True).clamp(min=1e-9), '(d2) posterior of the weights + 0.5 x kNN(50) vote share', bs=2048)
