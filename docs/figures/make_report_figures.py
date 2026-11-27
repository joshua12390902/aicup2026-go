"""Figures 2-4 and the example questions of chapter 6 (陸) of docs/competition_report.md, from the saved harness caches of the final version (R9).
  python -I docs/figures/make_report_figures.py
    -> docs/figures/fig2_contrib.png, fig3_identified.png, fig4_confusion.png (300 dpi); the example questions are printed as a Markdown table.
Questions: the three single-colour harness evaluations (45,972 questions), built exactly as experiments/diag_1119/harness_anatomy_r6.py builds them;
"with the channel" = the final form (question GBM .4 + set .3 + multi-task set .3) on the R9 channel (XTAG oid_mYr), "without" = GBM .5 + set .5 of the caches
without a channel. Reads only saved outputs (data_proc/exp/qbig, data_proc/exp/idnet/oid_t25nbm1L2Y.npz, runs/cv_AB*/oof.npz); trains nothing."""
import os, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); os.chdir(R); sys.path.insert(0, 'src')
from common import decide
from agg_compare import scores
OUT = 'docs/figures'; O = 'data_proc/exp/qbig'; SZ = [5, 10, 15, 20]; XT = 'oid_mYr'
L = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
from matplotlib import font_manager
import glob
for ff in glob.glob('/usr/share/fonts/**/NotoSansCJK-Regular.ttc', recursive=True): font_manager.fontManager.addfont(ff)  # fonts installed after matplotlib built its cache
CJKF = [f.name for f in font_manager.fontManager.ttflist if 'CJK' in f.name][:1] or ['Noto Sans CJK TC']
plt.rcParams.update({'font.family': CJKF + ['DejaVu Sans'], 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
g = np.load('data_proc/v11/games.npz'); o = np.load('data_proc/exp/idnet/oid_t25nbm1L2Y.npz'); idx = o['idx'].astype(np.int64)
pos = np.full(len(g['hd']), -1, np.int64); pos[idx] = np.arange(len(idx)); hasid = o['train'][:, :10].sum(1) > .5
TOPP, TOPI, PLAB, HD = o['topp'][:, 0], o['topi'][:, 0], o['plab'], g['hd'][:]  # load once: indexing an npz object re-reads the array every time
fam = lambda n, t, suf: (np.load(f'{O}/{n}_{t}{suf}.npy') + np.load(f'{O}/{n}N_{t}{suf}.npy')) / 2

def build(ref, seed, K):  # the question draw of qset_big.py (same as harness_anatomy_r6.py), keeping the games of every question
    zr = np.load(f'runs/cv_AB{ref}d{K}_v5/oof.npz'); key = zr['key'].astype(np.int64); hd = HD[key]; col = g['color'][key].astype(int)
    by = {int(p): s.values for p, s in pd.Series(np.arange(len(key))).groupby(zr['player'])}; rq = np.random.default_rng(seed); out = []
    for p in sorted(by):
        ii = by[p]; ii = ii[hd[ii] < 2]
        for _ in range(2):
            c = int(rq.integers(0, 2)); jj = ii[col[ii] == c]; jj = jj if len(jj) >= 5 else ii[col[ii] == 1 - c]
            if len(jj) >= 5:
                q = rq.choice(jj, min(int(rq.choice(SZ)), len(jj)), replace=False); out.append((p, key[q]))
    return out

rows = []
for ref, seed, K in (('D2', 0, 0), ('D1', 0, 0), ('D2', 1, 1)):
    suf = f'k{K}_q{seed}esR{ref}'; q = np.load(f'{O}/q_{suf}.npz'); qy, qp, qn = q['qy'], q['qp'], q['qn']; H = build(ref, seed, K)
    assert [h[0] for h in H] == list(qp) and [len(h[1]) for h in H] == list(qn)
    P0 = (fam('gbm', ref, suf) + fam('set', ref, suf)) / 2
    P1 = .4 * fam('gbm', ref + 'x' + XT, suf) + .3 * fam('set', ref + 'x' + XT, suf) + .3 * fam('set', ref + 'x' + XT + 'mt0', suf)
    a0, a1 = decide(P0), decide(P1)
    for i, (p, games) in enumerate(H):
        r = pos[games]; ok = (r >= 0) & hasid[np.maximum(r, 0)]; conf = ok & (TOPP[np.maximum(r, 0)] > .5)
        rows.append(dict(ev=f'{ref}-s{seed}', y=int(qy[i]), n=int(qn[i]), a0=int(a0[i]), a1=int(a1[i]), mx=float(P1[i].max()), p1=P1[i], cid=int(conf.sum()),
                         opp=[int(PLAB[TOPI[rr]]) for rr in r[conf]], hd1=int((HD[games] == 1).sum())))
D = pd.DataFrame(rows); D['sc0'] = scores(D.a0.values, D.y.values); D['sc1'] = scores(D.a1.values, D.y.values)
print(f'{len(D)} questions; without channel {D.sc0.mean():.4f}, with channel {D.sc1.mean():.4f}')

# Figure 2: contribution of each step (numbers of the table in 6.1 / chapter 陸, harness micro score)
steps = [('只看棋的內容', .739), ('＋對手身分通道第一版', .779), ('＋t5、樸素貝氏、m1', .806), ('＋m2、角色輪廓', .815), ('＋多任務集合模型', .816),
         ('＋m1、m2 訓練加長 (R6)', .824), ('＋m2 第二週期 (R7)', .8255), ('＋m2 四個週期 (R9)', .8267)]
f, ax = plt.subplots(figsize=(6.3, 3.0)); y = np.arange(len(steps))[::-1]
ax.barh(y, [s for _, s in steps], color=['#9aa5b1'] + ['#2f6f9f'] * (len(steps) - 1), height=.62)
for yy, (n, s) in zip(y, steps): ax.text(s + .002, yy, f'{s:.3f}' if s * 1000 % 1 == 0 else f'{s:.4f}', va='center', fontsize=9)
ax.set_yticks(y, [n for n, _ in steps]); ax.set_xlim(.70, .84); ax.set_xlabel('驗證分數（45,972 道模擬題）'); f.tight_layout(); f.savefig(f'{OUT}/fig2_contrib.png', dpi=300); plt.close(f)

# Figure 3: score by the number of games whose opponent was identified (fused posterior > .5)
bins = [(0, 0, '0'), (1, 1, '1'), (2, 2, '2'), (3, 4, '3–4'), (5, 7, '5–7'), (8, 20, '8+')]
sh, s0, s1 = [], [], []
for lo, hi, _ in bins:
    m = (D.cid >= lo) & (D.cid <= hi); sh.append(m.mean()); s0.append(D.sc0[m].mean()); s1.append(D.sc1[m].mean())
f, ax = plt.subplots(figsize=(6.3, 3.0)); x = np.arange(len(bins)); w = .38
ax.bar(x - w / 2, s0, w, color='#9aa5b1', label='不用對手身分通道'); ax.bar(x + w / 2, s1, w, color='#2f6f9f', label='使用對手身分通道')
for xx, a, b, s in zip(x, s0, s1, sh): ax.text(xx, max(a, b) + .01, f'{100 * s:.1f}%' if s < .1 else f'{100 * s:.0f}%', ha='center', fontsize=8, color='#444')
ax.set_xticks(x, [b[2] for b in bins]); ax.set_ylim(.6, .92); ax.set_xlabel('題目內認出對手（後驗 > 0.5）的局數；長條上方為題目比例'); ax.set_ylabel('驗證分數')
ax.legend(frameon=False, loc='upper left', fontsize=9); f.tight_layout(); f.savefig(f'{OUT}/fig3_identified.png', dpi=300); plt.close(f)
for (lo, hi, n), a, b, s in zip(bins, s0, s1, sh): print(f'identified {n:>4}: share {s:.3f} without {a:.3f} with {b:.3f}')

# Figure 4: confusion matrix of the final form, rows normalised
C = np.zeros((10, 10))
np.add.at(C, (D.y.values, D.a1.values), 1); C /= C.sum(1, keepdims=True)
f, ax = plt.subplots(figsize=(4.6, 3.9)); im = ax.imshow(C, cmap='Blues', vmin=0, vmax=1)
for i in range(10):
    for j in range(10):
        if C[i, j] >= .005: ax.text(j, i, f'{100 * C[i, j]:.0f}', ha='center', va='center', fontsize=7, color='white' if C[i, j] > .5 else '#222')
ax.set_xticks(range(10), L); ax.set_yticks(range(10), L); ax.set_xlabel('預測段位'); ax.set_ylabel('真實段位'); ax.spines[:].set_visible(False)
f.colorbar(im, fraction=.046, pad=.03); f.tight_layout(); f.savefig(f'{OUT}/fig4_confusion.png', dpi=300); plt.close(f)
print('per class score:', ' '.join(f'{L[c]} {D.sc1[D.y == c].mean():.3f}' for c in range(10)))
print(f'exact {(D.a1 == D.y).mean():.3f} adjacent {((D.a1 - D.y).abs() == 1).mean():.3f} far {((D.a1 - D.y).abs() >= 2).mean():.3f}')

# Example questions (10-game questions, first evaluation, deterministic choice): two the channel fixed, two it did not
E = D[(D.ev == 'D2-s0') & (D.n == 10)]
kinds = [('成功：通道把錯的答案改對', E[(E.a0 != E.y) & (E.a1 == E.y) & (E.cid >= 6)].sort_values('mx', ascending=False)),
         ('成功：通道把差兩級改成答對', E[((E.a0 - E.y).abs() >= 2) & (E.a1 == E.y)].sort_values('cid', ascending=False)),
         ('失敗：幾乎認不出對手', E[(E.a1 != E.y) & (E.cid <= 1)].sort_values('mx', ascending=False)),
         ('失敗：認出了對手仍差一級', E[((E.a1 - E.y).abs() == 1) & (E.cid >= 7)].sort_values('mx', ascending=False))]
print('\n| 例子 | 真實段位 | 不用通道 | 使用通道（最大機率） | 認出對手的局數 | 認出的對手的段位 |\n|---|---|---|---|---|---|')
for name, d in kinds:
    r = d.iloc[0]; cnt = pd.Series([L[v] for v in r.opp]).value_counts().reindex(L).dropna().astype(int)
    print(f"| {name} | {L[r.y]} | {L[r.a0]} | {L[r.a1]}（{r.mx:.2f}） | {r.cid}/10 | {'、'.join(f'{k}×{v}' for k, v in cnt.items()) or '—'} |")

# Numbers quoted in chapter 6 (陸) besides the figures: calibration of the final form, and the channel gain inside each question size
P = np.stack(D.p1.values); prior = np.bincount(D.y.values, minlength=10) / len(D)
print('calibration: max |mean probability - label share| =', f'{np.abs(P.mean(0) - prior).max():.4f}')
print(f'share of questions with 6-19 games: {(~D.n.isin([5, 10, 15, 20])).mean():.3f}')
D['g'] = D.sc1 - D.sc0; D['idb'] = pd.cut(D.cid / D.n, [-.01, .25, .5, .75, 1.01], labels=['<25%', '25-50%', '50-75%', '>=75%'])
print('channel gain by question size x share of games with an identified opponent:')
print(D[D.n.isin([5, 10, 15, 20])].pivot_table(index='n', columns='idb', values='g', aggfunc='mean', observed=False).round(3).to_string())
