"""E35 (2026-11-15): opponent-identity features from the opening identity networks FUSED with a middle-game naive-Bayes player model.
The identity networks (experiments/idnet3.py) read only the first 40 plies; this adds the evidence of the side's own moves in plies 41-240 (about 84 moves a side)
through three board-aware categorical factors per move (experiments/nbmid_feats.py: 3x3 shape, distances x line, 5x5 density x capture) and per-player
Dirichlet-smoothed tables. Everything here uses PLAYER IDS ONLY (no rank labels), cross-fitted by GAME fold exactly like the networks:
  tables of fold k     = own moves of the target sides (the storing player's side) of the games of the other four folds
  fusion parameters k  = fitted by the log-likelihood of the true player on half of NFIT held-out fold-k target sides (the other half is reported in <OUTTAG>_fuse.json)
  log posterior(p) = [ log P_networks(p) + w_prior log(n_p + 1) + scale[activity bucket of p] * sum_f w_f LL_f(p) ] / T          (9 parameters; "NBact")
  LL_f(p) = sum over the side's moves of log( theta_p,f(x) / theta_0,f(x) ),  theta_p,f = (counts_p + alpha_f theta_0,f) / (n_p + alpha_f)
Training games: the opponent side, scored by the networks / tables / parameters of the game's own fold; the storing player is excluded AFTER the fusion.
Test games: one summary per fold (test_f, test_topi_f, test_topp_f) and the summary of the mean posterior (test) - the layout of experiments/idnet_feats.py, so
experiments/oid_stack.py, chain_oid_h.sh and chain_oid_sub.sh run unchanged on the output.
  python experiments/idnet_nbfuse.py OUTTAG TAG[,TAG2...] [TEMP=1.25] [FOLDS=0,1,2,3,4]     -> data_proc/exp/idnet/oid_<OUTTAG>[_f<folds>].npz, <OUTTAG>_fuse.json
  NB=0   no naive-Bayes term: must reproduce idnet_feats.py (regression test)          NB=act (default)   the fusion above
  NBF=geo,shp,den   factors used (default all three)      NFIT=20000   held-out target sides per fold for the fit / the report
  MID=<TAG>[,<TAG2>...]   also the board-aware identity NETWORKS of experiments/midnet.py (spec kind 'mid') / experiments/midnet2.py (kind 'mid2'), weights
              <TAG>_fold<k>.pt: the log posterior of each enters the fusion with one more fitted weight (+ w_mid log P_mid(p), outside the activity scale)
  MID_TTA=1|2|4|8   kind 'mid2' only: mean log posterior over that many board symmetries at inference (midnet2_lib.mid2_logp; default 1 = none). With MID_TTA > 1 the
              report pass over the unseen TARGET sides of the fold covers every 12th chunk of 8,192 only (the opponent sides, the fit and the test are always
              complete; the first chunks alone are not representative: games are stored by class file, and the first players are identified far more often)
  MID_SWAP=<TAG>:<TAG2>[,...]   (2026-11-18, fixed-downstream check) the fusion parameters are FITTED with the networks of MID, then the weights of <TAG> are replaced by
              those of <TAG2> (same architecture) for every score that is written out (opponent sides, test, report pass); <OUTTAG>_fuse.json gets 'fused_swap'
The output npz also holds fuse_nll / fuse_hit [folds, NFIT / 2]: per-side values of the fused posterior on the report half (for paired comparisons of two runs)."""
import os, sys, time, json
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from idnet_lib import load_games, test_rows, Net, player_probs, summarise, O, K, ROOT
MID = os.environ.get('MID', ''); MIDS = [t for t in MID.split(',') if t]; NM = len(MIDS); MTTA = int(os.environ.get('MID_TTA', '1')); assert MTTA in (1, 2, 4, 8); assert not MIDS or os.environ.get('NB', 'act') != '0', 'MID needs the fusion (NB=act): with NB=0 the board-aware networks would be skipped silently'
SWAP = dict(v.split(':') for v in os.environ.get('MID_SWAP', '').split(',') if v); assert all(t in MIDS for t in SWAP), 'MID_SWAP: the replaced tag must be in MID'
OUTTAG = sys.argv[1]; TEMP = float(sys.argv[3]) if len(sys.argv) > 3 else 1.25; FOLDS = [int(v) for v in (sys.argv[4] if len(sys.argv) > 4 else '0,1,2,3,4').split(',')]; dev = 'cuda'; t0 = time.time(); SPECS = []
NBM = os.environ.get('NB', 'act'); FACT = os.environ.get('NBF', 'geo,shp,den').split(','); NFIT = int(os.environ.get('NFIT', '20000')); ALPHA = {'geo': 300., 'shp': 30., 'den': 30.}; EDGES = [50, 150, 400]; CH = 8192
for t in sys.argv[2].split(','):
    tag = t.split(':')[0]; sp = f'{O}/{tag}_spec.json'
    if os.path.exists(sp): c = json.load(open(sp)); SPECS.append((tag, dict(L=c['L'], D=c['D'], NL=c['NL'], cproto=c['cproto'], sub=c['sub'], ctx=c.get('ctx', 0), aux=c.get('aux', 0)), c.get('scale', 30.)))
    else: a = (t.split(':') + ['256', '4'])[:3]; SPECS.append((tag, dict(L=40, D=int(a[1]), NL=int(a[2]), cproto=0, sub=1), 30.))
assert len({c['L'] for _, c, _ in SPECS}) == 1 and len({s_ for _, _, s_ in SPECS}) == 1; L = SPECS[0][1]['L']; S_ = SPECS[0][2]
A = load_games(L); SEQ, pl, col, fold, NP, onehot, idx = A['SEQ'], A['pl'], A['col'], A['fold'], A['NP'], A['onehot'], A['idx']; G = len(idx); TX, TC, keys = test_rows(L)
if NBM != '0':   # middle-game features: [games, 200 slots] per factor, -1 = no move; a side's own moves are the slots of its parity (slot s = ply 40 + s)
    Fz = np.load(f'{ROOT}/data_proc/exp/nbmid/feats_p240.npz'); assert (Fz['idx'] == idx).all(); Tz = np.load(f'{ROOT}/data_proc/exp/nbmid/feats_test_p240.npz'); assert (Tz['key'] == keys).all() and (Tz['col_opp'] == TC.cpu().numpy()).all()
    V = {'geo': 180, 'shp': int(Fz['n_can']), 'den': 98}
    def gpu(a): a = a.astype(np.int32); a[a == 65535] = -1; return torch.tensor(a.astype(np.int16), device=dev)
    X = {f: gpu(Fz[f]) for f in FACT}; XT = {f: gpu(Tz[f]) for f in FACT}; del Fz, Tz; ar100 = 2 * torch.arange(100, device=dev)
    def hist(Xf, rows, c, v):   # [n, v] counts of the factor values over the own moves of the side of colour c in the games `rows`
        vals = Xf[rows].gather(1, c[:, None] + ar100[None, :]).long() + 1; return torch.zeros((len(rows), v + 1), device=dev).scatter_add_(1, vals, torch.ones_like(vals, dtype=torch.float32))[:, 1:]
    def tables(tr):   # per-player log-likelihood-ratio tables from the target sides of the games `tr`
        LT = {}
        for f in FACT:
            v = V[f]; C = torch.zeros(NP * (v + 1), device=dev, dtype=torch.float64)
            for b in range(0, len(tr), 100000):
                r = tr[b:b + 100000]; vals = X[f][r].gather(1, col[r][:, None] + ar100[None, :]).long() + 1; C += torch.bincount((pl[r][:, None] * (v + 1) + vals).ravel(), minlength=NP * (v + 1)).double()
            C = C.view(NP, v + 1)[:, 1:]; th0 = (C.sum(0) + 1) / (C.sum() + v); a = ALPHA[f]; LT[f] = (torch.log((C + a * th0[None, :]) / (C.sum(1, keepdim=True) + a)) - torch.log(th0)[None, :]).float()
        return LT
    NF_ = len(FACT)
    def fuse(lb, LLs, th, tb, lpri, lm=()):   # th = [log T, w_prior, w_f ..., log scale per activity bucket (4), (w_mid per board-aware network)]; lm = their log posteriors
        nb = sum(th[2 + i] * LLs[i] for i in range(NF_)); z = lb + th[1] * lpri[None, :] + nb * torch.exp(th[2 + NF_:6 + NF_])[tb][None, :]
        for i, l_ in enumerate(lm): z = z + th[6 + NF_ + i] * l_
        return z / torch.exp(th[0])
    MSP = []; MLOAD = []; MSCORE = []; GMS = {}   # per board-aware network: spec, constructor, scorer (model, rows, colours, test?) -> log player posterior; GMS: the game arrays on the GPU, shared by networks with the same ply range and window
    for mt in MIDS:
        sp_ = json.load(open(f'{O}/{mt}_spec.json')); MSP.append(sp_)
        if sp_['kind'] == 'mid':
            from midnet_lib import Boards, MidNet, mid_logp, ND; assert all(f in FACT for f in sp_['factors']); md_ = np.load(f'{ND}/md_p240.npz'); assert (md_['idx'] == idx).all(); mt_ = np.load(f'{ND}/md_test_p240.npz'); assert (mt_['key'] == keys).all()
            BD = Boards(md_['M'], md_['DEATH'], sp_['win'], dev); BDT = Boards(mt_['M'], mt_['DEATH'], sp_['win'], dev); del md_, mt_; XM = {f: X[f] for f in sp_['factors']}; XMT = {f: XT[f] for f in sp_['factors']}
            MLOAD.append(lambda sp=sp_: MidNet(NP, sp['V'], D=sp['D'], NL=sp['NL'], win=sp['win'], hid=sp['hid'], drop=sp['drop'])); MSCORE.append(lambda m, rows, c, test, sp=sp_, a=(XM, BD), b=(XMT, BDT): mid_logp(m, *(b if test else a), rows, c, sp['scale']))
        else:
            from midnet2_lib import Games, MidNet2, mid2_logp, ND as ND2; assert sp_['kind'] == 'mid2'; md_ = np.load(f'{ND2}/md_p{sp_["P"]}.npz'); assert (md_['idx'] == idx).all(); mt_ = np.load(f'{ND2}/md_test_p{sp_["P"]}.npz'); assert (mt_['key'] == keys).all() and (mt_['col_opp'] == TC.cpu().numpy()).all()
            if (sp_['P'], sp_['win']) not in GMS: GMS[(sp_['P'], sp_['win'])] = (Games(md_['M'], md_['DEATH'], md_['n'], sp_['win'], dev), Games(mt_['M'], mt_['DEATH'], mt_['n'], sp_['win'], dev))
            GM, GMT = GMS[(sp_['P'], sp_['win'])]; del md_, mt_
            MLOAD.append(lambda sp=sp_: MidNet2(NP, P=sp['P'], D=sp['D'], NL=sp['NL'], win=sp['win'], hid=sp['hid'], tokl=sp['tokl'], drop=sp['drop'])); MSCORE.append(lambda m, rows, c, test, sp=sp_, a=GM, b=GMT: mid2_logp(m, b if test else a, rows, c, sp['scale'], tta=MTTA))
def metrics(z, y, bucket_y, keep=None):   # z [n, players] logits of held-out TARGET sides, y true players; keep: a list that receives (per-side NLL, per-side hit)
    lp = torch.log_softmax(z, 1); P = lp.exp(); n = len(y); ar = torch.arange(n, device=dev); top = P.argmax(1); hit = (top == y).float(); pm = P.max(1).values
    if keep is not None: keep.append((-lp[ar, y].cpu().numpy().astype(np.float32), hit.cpu().numpy().astype(np.float32)))
    zm = z.clone(); zm[ar, y] = -1e9; Pm = torch.softmax(zm, 1).max(1).values; sh = float((pm > .9).float().mean()); pr = float(hit[pm > .9].mean()); fm = float((Pm > .9).float().mean())
    return dict(top1=float(hit.mean()), top5=float((P.topk(5, 1).indices == y[:, None]).any(1).float().mean()), nll=float(-lp[ar, y].mean()), share9=sh, prec9=pr, share5=float((pm > .5).float().mean()), prec5=float(hit[pm > .5].mean()),
                masked9=fm, masked5=float((Pm > .5).float().mean()), mix_prec9=.85 * sh * pr / (.85 * sh + .15 * fm + 1e-12), top1_by_activity=[float(hit[bucket_y == b].mean()) for b in range(4)])
TRAIN = np.zeros((G, 12), np.float32); TOPI = np.zeros((G, 5), np.int32); TOPP = np.zeros((G, 5), np.float32); PT = torch.zeros((len(keys), NP), device=dev); acc = []; TESTF = []; TTI = []; TTP = []; REP = {}; PARS = []; KEEP = []
for k in FOLDS:
    ms = []
    for tag, c, _ in SPECS:
        m = Net(NP, **c).to(dev); m.load_state_dict(torch.load(f'{O}/{tag}_fold{k}.pt', map_location=dev, weights_only=True)); ms.append(m)   # our own state dicts (tensors only)
    te = torch.nonzero(fold == k)[:, 0]; ten = te.cpu().numpy(); th = None
    if NBM != '0':
        tr = torch.nonzero(fold != k)[:, 0]; LT = tables(tr); ng = torch.bincount(pl[tr], minlength=NP).float(); lpri = torch.log(ng + 1); tb = torch.bucketize(ng, torch.tensor(EDGES, device=dev, dtype=torch.float32), right=True)
        # fit the fusion on held-out target sides of this fold (player ids only): half A fits, half B is reported
        g_ = torch.Generator(device='cpu').manual_seed(100 + k); sel = te[torch.randperm(len(te), generator=g_)[:NFIT].to(dev)]; y = pl[sel]; hA = torch.arange(len(sel), device=dev) % 2 == 0
        lb = torch.log(player_probs(ms, SEQ[sel], col[sel], temp=TEMP, scale=S_) + 1e-30); LLs = [torch.cat([hist(X[f], sel[b:b + CH], col[sel[b:b + CH]], V[f]) @ LT[f].T for b in range(0, len(sel), CH)]) for f in FACT]
        mids = []
        for mt, ld in zip(MIDS, MLOAD): m_ = ld().to(dev); m_.load_state_dict(torch.load(f'{O}/{mt}_fold{k}.pt', map_location=dev, weights_only=True)); m_.eval(); mids.append(m_)
        lm = [sc(m_, sel, col[sel], False) for m_, sc in zip(mids, MSCORE)]
        th = torch.zeros(2 + len(FACT) + 4 + NM, device=dev); th[2:2 + len(FACT)] = .15; th.requires_grad_(True); opt = torch.optim.LBFGS([th], lr=.5, max_iter=80, line_search_fn='strong_wolfe'); nA = int(hA.sum()); arA = torch.arange(nA, device=dev)
        lbA, LLA, yA = lb[hA], [l_[hA] for l_ in LLs], y[hA]; lmA = [l_[hA] for l_ in lm]
        def clo():
            opt.zero_grad(); z = fuse(lbA, LLA, th, tb, lpri, lmA); l_ = (torch.logsumexp(z, 1) - z[arA, yA]).mean(); l_.backward(); return l_
        opt.step(clo); th = th.detach(); by = tb[y[~hA]]
        REP[k] = dict(base=metrics(lb[~hA], y[~hA], by), fused=metrics(fuse(lb[~hA], [l_[~hA] for l_ in LLs], th, tb, lpri, [l_[~hA] for l_ in lm]), y[~hA], by, KEEP), params=dict(T=float(torch.exp(th[0])), w_prior=float(th[1]), **{f'w_{f}': float(th[2 + i]) for i, f in enumerate(FACT)}, scale=[float(v) for v in torch.exp(th[2 + NF_:6 + NF_])], **{f'w_mid_{mt}': float(th[6 + NF_ + i]) for i, mt in enumerate(MIDS)}),
                      **{f'alone_{mt}': metrics(lm[i][~hA], y[~hA], by) for i, mt in enumerate(MIDS)},
                      n_report=int((~hA).sum()), bucket_share=[float((by == b).float().mean()) for b in range(4)]); PARS.append(th.cpu().numpy())
        if SWAP:   # the parameters above stay; from here on the swapped weights score everything
            for i_, mt in enumerate(MIDS):
                if mt in SWAP:
                    s1, s2 = MSP[i_], json.load(open(f'{O}/{SWAP[mt]}_spec.json')); assert all(s1.get(q) == s2.get(q) for q in ('kind', 'P', 'D', 'NL', 'win', 'hid', 'tokl', 'drop', 'factors', 'scale')), f'MID_SWAP: {SWAP[mt]} is not the architecture of {mt}'
                    mids[i_].load_state_dict(torch.load(f'{O}/{SWAP[mt]}_fold{k}.pt', map_location=dev, weights_only=True)); mids[i_].eval()
            lm2 = [sc(m_, sel, col[sel], False) for m_, sc in zip(mids, MSCORE)]; f2 = metrics(fuse(lb[~hA], [l_[~hA] for l_ in LLs], th, tb, lpri, [l_[~hA] for l_ in lm2]), y[~hA], by); REP[k]['fused_swap'] = f2; REP[k]['swap'] = SWAP
            for i_, mt in enumerate(MIDS):
                if mt in SWAP: REP[k][f'alone_swap_{SWAP[mt]}'] = metrics(lm2[i_][~hA], y[~hA], by)
            print(f'fold {k} fusion with the parameters above and the weights swapped {SWAP}: top-1 {f2["top1"]:.4f}, NLL {f2["nll"]:.3f}, > .9 share {f2["share9"]:.3f} precision {f2["prec9"]:.3f}, > .5 share {f2["share5"]:.3f} precision {f2["prec5"]:.3f}; by activity {np.round(f2["top1_by_activity"], 3)} | swapped network(s) alone: ' + ', '.join(f'{SWAP[mt]} top-1 {REP[k]["alone_swap_" + SWAP[mt]]["top1"]:.4f} NLL {REP[k]["alone_swap_" + SWAP[mt]]["nll"]:.3f}' for mt in MIDS if mt in SWAP), flush=True); del lm2
        del lb, LLs, lbA, LLA, lm, lmA
        b_, f_ = REP[k]['base'], REP[k]['fused']; print(f'fold {k} fusion (half B, {REP[k]["n_report"]} target sides): top-1 {b_["top1"]:.4f} -> {f_["top1"]:.4f}, NLL {b_["nll"]:.3f} -> {f_["nll"]:.3f}, > .9 share {b_["share9"]:.3f} -> {f_["share9"]:.3f} precision {b_["prec9"]:.3f} -> {f_["prec9"]:.3f}, masked > .9 {b_["masked9"]:.4f} -> {f_["masked9"]:.4f}, 85/15 precision {b_["mix_prec9"]:.3f} -> {f_["mix_prec9"]:.3f}; by activity {np.round(b_["top1_by_activity"], 3)} -> {np.round(f_["top1_by_activity"], 3)}; params {json.dumps(REP[k]["params"])[:260]}', flush=True)
        off = np.cumsum([0] + [V[f] for f in FACT]); LTW = torch.cat([th[2 + i] * LT[f] for i, f in enumerate(FACT)], 1) * torch.exp(th[2 + NF_:6 + NF_])[tb][:, None]; pri_t = th[1] * lpri; Tf = float(torch.exp(th[0])); wm = [float(th[6 + NF_ + i]) for i in range(NM)]; del LT   # [players, all factor values], weights and bucket scale folded in
    @torch.no_grad()
    def post(x, c, Xs, rows, excl=None, test=False):   # fused player posterior of the sides (x, c); Xs = factor arrays, rows = their rows
        P = player_probs(ms, x, c, excl, TEMP, S_, bs=len(x))
        if th is None: return P
        H = torch.cat([hist(Xs[f], rows, c, V[f]) for f in FACT], 1); z = torch.log(P + 1e-30) + pri_t[None, :] + H @ LTW.T
        for w_, m_, sc in zip(wm, mids, MSCORE): z = z + w_ * sc(m_, rows, c, test)
        if excl is not None: z.scatter_(1, excl[:, None], -1e9)   # after the fusion: the naive-Bayes term can outweigh the floor of the excluded player
        return torch.softmax(z / Tf, 1)
    hit = []; nll = []
    for b in range(0, len(te), CH):
        r = te[b:b + CH]
        if MTTA == 1 or (b // CH) % 12 == 0: P = post(SEQ[r], col[r], X if th is not None else None, r); hit.append((P.argmax(1) == pl[r]).cpu().numpy()); nll.append(-torch.log(P.gather(1, pl[r][:, None]) + 1e-12)[:, 0].cpu().numpy())   # unseen target sides (report only)
        P = post(SEQ[r], 1 - col[r], X if th is not None else None, r, excl=pl[r]); tk = P.topk(5, 1); rn = r.cpu().numpy(); TRAIN[rn] = summarise(P, onehot); TOPI[rn] = tk.indices.cpu().numpy(); TOPP[rn] = tk.values.cpu().numpy(); del P   # opponent sides
    acc.append((float(np.concatenate(hit).mean()), float(np.concatenate(nll).mean()))); Pq = torch.cat([post(TX[b:b + CH], TC[b:b + CH], XT if th is not None else None, torch.arange(b, min(b + CH, len(keys)), device=dev), test=True) for b in range(0, len(keys), CH)])
    TESTF.append(summarise(Pq, onehot)); tq_ = Pq.topk(5, 1); TTI.append(tq_.indices.cpu().numpy().astype(np.int32)); TTP.append(tq_.values.cpu().numpy()); PT += Pq / len(FOLDS); del Pq
    print(f'fold {k}: {len(ms)} network(s){"" if th is None else " + middle-game naive Bayes"}{" + board-aware network(s) " + MID if MID and th is not None else ""}; unseen target sides top-1 {acc[-1][0]:.3f} NLL {acc[-1][1]:.3f}  ({time.time() - t0:.0f}s)', flush=True); del ms
tt = PT.topk(5, 1); name = f'{O}/oid_{OUTTAG}{"" if len(FOLDS) == K else "_f" + "".join(map(str, FOLDS))}.npz'; TEST = summarise(PT, onehot)
np.savez(name, idx=idx, train=TRAIN, test=TEST, test_f=np.stack(TESTF), test_topi_f=np.stack(TTI), test_topp_f=np.stack(TTP), test_key=keys, base=np.bincount(A['plab'], minlength=10) / NP, fold=fold.cpu().numpy(), acc=np.array(acc), topi=TOPI, topp=TOPP, test_topi=tt.indices.cpu().numpy().astype(np.int32), test_topp=tt.values.cpu().numpy(), plab=A['plab'], temp=TEMP, specs=np.array([s_[0] for s_ in SPECS]), nb=np.array(NBM), nb_factors=np.array(FACT), nb_params=np.array(PARS), mid=np.array(MID), mid_tta=np.array(MTTA), acc_sub=np.array(MTTA > 1), **({'fuse_nll': np.stack([a_ for a_, _ in KEEP]), 'fuse_hit': np.stack([b_ for _, b_ in KEEP])} if KEEP else {}))
if REP: json.dump({'outtag': OUTTAG, 'networks': [s_[0] for s_ in SPECS], 'mid': MID, 'mid_tta': MTTA, 'temp': TEMP, 'factors': FACT, 'alpha': ALPHA, 'activity_edges': EDGES, 'folds': {str(k): v for k, v in REP.items()}}, open(f'{O}/{OUTTAG}{"" if len(FOLDS) == K else "_f" + "".join(map(str, FOLDS))}_fuse.json', 'w'), indent=1)
m_ = np.isin(fold.cpu().numpy(), FOLDS); tf = np.stack(TESTF)
print(f'{name}: networks {[s_[0] for s_ in SPECS]}, temperature {TEMP}, naive Bayes {NBM} {FACT if NBM != "0" else ""}; mean unseen top-1 {np.mean([a[0] for a in acc]):.3f}; largest player posterior: training opponent sides mean {TRAIN[m_, 10].mean():.3f}, > .9 {np.mean(TRAIN[m_, 10] > .9):.3f}, > .5 {np.mean(TRAIN[m_, 10] > .5):.3f} | test per fold mean {tf[:, :, 10].mean():.3f}, > .9 {np.mean(tf[:, :, 10] > .9):.3f}, > .5 {np.mean(tf[:, :, 10] > .5):.3f} | test, mean posterior over the folds: mean {TEST[:, 10].mean():.3f}, > .9 {np.mean(TEST[:, 10] > .9):.3f}')
