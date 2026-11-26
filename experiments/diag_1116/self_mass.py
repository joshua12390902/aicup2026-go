"""Review 2026-11-16 (lens: harness vs test validity of m2). How much posterior mass does an identity network put on the STORING player p when it scores the
OPPONENT side of p's game (before p is excluded)?  The board-aware networks read p's stones in every window (m2 also p's opening and endgame stones), so an
embedding contaminated by the context can drift towards p's own prototype. In the harness that mass sits on the one class that is excluded afterwards
(harmless); on the test the context is an unknown player and the same drift lands on the classes nearest to the test player's style (not excluded, wrong
answers). Mass on p is therefore an upper bound of an effect the harness hides. Null: mass on a random other player (1 / 8,007 = 0.000125).
CPU only (2 threads), fold-0 models, a random sample of fold-0 games (the models never saw them).
  python -I self_mass.py N SPEC [SPEC ...]      SPEC = t2:384:6 | t5 | m1 | m2  (spec files data_proc/exp/idnet/<tag>_spec.json; weights <tag>_fold0.pt)
Printed per network: target side (p is the mover): mean P(p), top-1 rate; opponent side: mean / median / 99th pct of P(p), share P(p) > .01 / .1 / .5, share with
p ranked first; and the share of opponent sides whose largest posterior among q != p crosses .5 / .9 ONLY through the renormalisation 1 / (1 - P(p))."""
import os, sys, json, time
os.environ.setdefault('CUDA_VISIBLE_DEVICES', ''); os.environ.setdefault('OMP_NUM_THREADS', '2')
import numpy as np, torch
torch.set_num_threads(2); R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, f'{R}/experiments'); O = os.environ.get('SM_DIR', f'{R}/data_proc/exp/idnet'); dev = 'cpu'   # SM_DIR: where <tag>_spec.json / <tag>_fold0.pt live (smoke tests)
import warnings; warnings.filterwarnings('ignore', message='.*CUDA is not available.*'); warnings.filterwarnings('ignore', message='.*autocast.*')
N = int(sys.argv[1]); SPEC = sys.argv[2:]; t0 = time.time(); rng = np.random.default_rng(5)
g = np.load(f'{R}/data_proc/v11/games.npz'); HD = g['hd']; NMV = g['n_moves']; idx = np.flatnonzero((HD <= 1) & (NMV >= 40)); fold = (idx.astype(np.int64) * 2654435761 % 1000003) % 5
PLY = g['player'][idx].astype(np.int64); COL = g['color'][idx].astype(np.int64); NP = int(PLY.max()) + 1; ntr = np.bincount(PLY[fold != 0], minlength=NP)
sub = np.sort(rng.choice(np.flatnonzero(fold == 0), N, replace=False)); p = torch.tensor(PLY[sub]); c = torch.tensor(COL[sub]); rows = torch.arange(N)
res = {}
def summary(name, lt, lo):   # lt, lo [N, NP] log posteriors of the target / opponent side
    Pt = lt.exp(); Po = lo.exp(); ar = torch.arange(N); pt = Pt[ar, p]; po = Po[ar, p].double().numpy(); rnd = Po[ar, torch.tensor((PLY[sub] + rng.integers(1, NP, N)) % NP)].double().numpy()
    Pm = Po.clone(); Pm[ar, p] = 0; mx = Pm.max(1).values.double().numpy(); mx_ren = mx / np.maximum(1 - po, 1e-12)
    rank1 = (Po.argmax(1) == p).float().mean().item(); nb = np.searchsorted([50, 150, 400], ntr[PLY[sub]], side='right')
    print(f'{name}: target side mean P(p) {pt.mean():.4f}, top-1 {(Pt.argmax(1) == p).float().mean():.4f} | OPPONENT side: mean P(p) {po.mean():.5f} (random other player {rnd.mean():.6f}), median {np.median(po):.2e}, '
          f'99th pct {np.percentile(po, 99):.4f}; share P(p) > .01 {np.mean(po > .01):.4f}, > .1 {np.mean(po > .1):.4f}, > .5 {np.mean(po > .5):.4f}; p ranked first {rank1:.4f}', flush=True)
    print(f'      largest posterior among q != p: > .5 {np.mean(mx_ren > .5):.4f} after renormalisation ({np.mean((mx <= .5) & (mx_ren > .5)):.4f} only through it), > .9 {np.mean(mx_ren > .9):.4f} ({np.mean((mx <= .9) & (mx_ren > .9)):.4f} only through it)'
          f' | mean P(p) by p\'s training games <50/50-150/150-400/>=400: ' + '/'.join(f'{po[nb == b].mean():.5f}' for b in range(4)) + f'  ({time.time() - t0:.0f}s)', flush=True)
    res[name] = dict(po=po, pt=pt.numpy(), mx=mx, mx_ren=mx_ren)
for spec in SPEC:
    tag = spec.split(':')[0]; sp = f'{O}/{tag}_spec.json'; cfg = json.load(open(sp)) if os.path.exists(sp) else None; W_ = torch.load(f'{O}/{tag}_fold0.pt', map_location='cpu', weights_only=True)
    if cfg is None or cfg.get('kind') is None:   # opening network (idnet_lib.Net), first 40 plies; scored at temperature 1.25 as in idnet_nbfuse
        from idnet_lib import Net
        if cfg is None: a = (spec.split(':') + ['256', '4'])[:3]; c_ = dict(L=40, D=int(a[1]), NL=int(a[2]), cproto=0, sub=1); S_ = 30.
        else: c_ = dict(L=cfg['L'], D=cfg['D'], NL=cfg['NL'], cproto=cfg['cproto'], sub=cfg['sub'], ctx=cfg.get('ctx', 0), aux=cfg.get('aux', 0)); S_ = cfg.get('scale', 30.)
        m = Net(NP, **c_); m.load_state_dict(W_); m.eval(); mv = np.load(f'{R}/data_proc/v11/moves.npy', mmap_mode='r'); L = c_['L']
        X = torch.tensor(np.asarray(mv[(g['move_ptr'][idx[sub]][:, None] + np.arange(L)[None, :]).ravel()]).reshape(N, L).astype(np.int64))
        def lp(cc):
            out = []
            with torch.no_grad():
                for b in range(0, N, 256): z = S_ * m.logits(m.emb(X[b:b + 256], cc[b:b + 256]), cc[b:b + 256]).float() / 1.25; out.append(torch.log_softmax(z, 1))
            return torch.cat(out)
        summary(spec, lp(c), lp(1 - c))
    elif cfg['kind'] == 'mid':
        from midnet_lib import Boards, MidNet, mid_logp, ND
        md = np.load(f'{ND}/md_p240.npz'); assert (md['idx'] == idx).all(); M = md['M'][sub]; D = md['DEATH'][sub]; del md; bd = Boards(M, D, cfg['win'], dev)
        Fz = np.load(f'{R}/data_proc/exp/nbmid/feats_p240.npz'); Xf = {}
        for f in cfg['factors']: a = Fz[f][sub].astype(np.int32); a[a == 65535] = -1; Xf[f] = torch.tensor(a.astype(np.int16))
        del Fz; m = MidNet(NP, cfg['V'], D=cfg['D'], NL=cfg['NL'], win=cfg['win'], hid=cfg['hid'], drop=cfg['drop']); m.load_state_dict(W_); m.eval()
        summary(spec, mid_logp(m, Xf, bd, rows, c, cfg['scale'], bs=256), mid_logp(m, Xf, bd, rows, 1 - c, cfg['scale'], bs=256))
    else:
        from midnet2_lib import Games, MidNet2, mid2_logp, ND
        md = np.load(f'{ND}/md_p{cfg["P"]}.npz'); assert (md['idx'] == idx).all(); M = md['M'][sub]; D = md['DEATH'][sub]; n_ = md['n'][sub]; del md; gm = Games(M, D, n_, cfg['win'], dev)
        m = MidNet2(NP, P=cfg['P'], D=cfg['D'], NL=cfg['NL'], win=cfg['win'], hid=cfg['hid'], tokl=cfg['tokl'], drop=cfg['drop']); m.load_state_dict(W_); m.eval()
        summary(spec, mid2_logp(m, gm, rows, c, cfg['scale'], bs=128), mid2_logp(m, gm, rows, 1 - c, cfg['scale'], bs=128))
np.savez(os.path.join(os.environ.get('SM_OUT', f'{R}/data_proc/exp/nbmid'), f'self_mass_{N}.npz'),   # (repo copy: saved under data_proc/exp/nbmid unless SM_OUT is set)
          sub=sub, **{f'{k}__{kk}': v for k, d in res.items() for kk, v in d.items()})
