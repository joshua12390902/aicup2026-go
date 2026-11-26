"""Architecture figure of the final pipeline (R9, submission_d1qr5.csv) for the competition report.
  python -I docs/figures/make_architecture.py
    -> docs/figures/architecture_en.png / .svg / .pdf   (English labels; text as outlines, self-contained)
       docs/figures/architecture_zh.svg                 (Traditional Chinese labels; text kept as text and drawn with the viewer's CJK font)
       docs/figures/architecture_zh.png                 (only if a CJK font is installed on this machine)
No data is read. Every number in the figure is copied from docs/competition_report.md (chapters 2 and 6).
Layout unit = 0.1 inch (7.2 pt); the y axis points down. Every text that sits in a box is registered with the width it may use, and the script stops if one does
not fit (Latin text measured with DejaVu Sans, CJK characters counted as 1 em)."""
import logging, os, sys, warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_agg import RendererAgg
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

OUT = os.path.dirname(os.path.abspath(__file__)); U = 7.2; W, H = 80.0, 96.0
INK = '#1F2933'; GREY = '#52606D'; LINE = '#9AA5B1'; ARW = '#3E4C59'
BLUE, BLUE_L = '#2B6CB0', '#DCEBFA'; GREEN, GREEN_L = '#2F855A', '#DDF3E7'; ORANGE, ORANGE_L = '#C05621', '#FDE3CC'; PURPLE, PURPLE_L = '#5B4BB0', '#E7E2F7'; SLATE, SLATE_L = '#486581', '#E4EAF1'
CJK = ['Noto Sans TC', 'Noto Sans CJK TC', 'Microsoft JhengHei', 'PingFang TC', 'Heiti TC', 'Source Han Sans TC']
logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR); warnings.filterwarnings('ignore', message='Glyph .* missing')
_R = RendererAgg(10, 10, 72)
wide = lambda ch: 0x2E80 <= ord(ch) <= 0x9FFF or 0xF900 <= ord(ch) <= 0xFAFF or 0xFF00 <= ord(ch) <= 0xFFEF
def tw(s, fs, bold=False):   # text width in layout units
    rest = ''.join(c for c in s if not wide(c)); w = sum(wide(c) for c in s) * fs
    if rest: w += _R.get_text_width_height_descent(rest, FontProperties(family='DejaVu Sans', size=fs, weight='bold' if bold else 'normal'), False)[0]
    return w / U


def draw(lang):
    L = lambda en, zh: en if lang == 'en' else zh
    family = ['DejaVu Sans'] if lang == 'en' else CJK + ['sans-serif']; fits = []
    fig = plt.figure(figsize=(W / 10, H / 10)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')

    def T(x, y, s, fs=6.8, bold=False, color=INK, ha='center', maxw=None, z=6):   # one line, vertically centred on y
        ax.text(x, y + .35 * fs / U, s, fontsize=fs, fontweight='bold' if bold else 'normal', color=color, ha=ha, va='baseline', family=family, zorder=z)
        if maxw is not None: fits.append((s, tw(s, fs, bold), maxw))
    def TL(x, yc, rows, ha='center', maxw=None):   # rows of (text, size, bold, colour), the block vertically centred on yc
        hs = [1.3 * r[1] / U for r in rows]; y = yc - sum(hs) / 2
        for (s, fs, bold, color), h in zip(rows, hs): T(x, y + h / 2, s, fs, bold, color, ha, maxw); y += h
    def box(x, y, w, h, fc='white', ec=INK, lw=.9, r=.7, ls='-', z=2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    def arrow(pts, color=ARW, lw=1.0, z=4):
        if len(pts) > 2: ax.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=color, lw=lw, solid_capstyle='butt', solid_joinstyle='miter', zorder=z)
        ax.add_patch(FancyArrowPatch(pts[-2], pts[-1], arrowstyle='-|>', mutation_scale=7.5, shrinkA=0, shrinkB=0, lw=lw, color=color, zorder=z))
    def line(pts, color=ARW, lw=1.0, z=4): ax.plot([p[0] for p in pts], [p[1] for p in pts], color=color, lw=lw, solid_capstyle='butt', zorder=z)
    def slab(x, y, w, h, nw, name, desc, ec, fc, right=None):   # a model row: tinted name cell, description, optional right-hand value
        box(x, y, w, h, 'white', ec, .9, z=2); box(x, y, nw, h, fc, 'none', 0, z=3); ax.add_patch(Rectangle((x + nw - .8, y + .05), .8, h - .1, fc=fc, ec='none', zorder=3))
        box(x, y, w, h, 'none', ec, .9, z=5); line([(x + nw, y), (x + nw, y + h)], ec, .7, 5)
        TL(x + nw / 2, y + h / 2, [(s, 6.8, True, INK) for s in name], maxw=nw - .6)
        rw = 4.1 if right is not None else 0
        TL(x + nw + .7, y + h / 2, [(s, 6.6, False, INK) for s in desc], ha='left', maxw=w - nw - rw - 1.1)
        if right is not None: T(x + w - rw / 2, y + h / 2, right, 7.4, True, ec, maxw=rw - .4)
    def hist(x, y, w, h, vals, color):   # a small 10-class posterior
        box(x, y, w, h, 'white', LINE, .6, .35); bw = (w - .8) / len(vals)
        for i, v in enumerate(vals): bh = (h - .9) * v / max(vals); ax.add_patch(Rectangle((x + .4 + i * bw + .07, y + h - .4 - bh), bw - .14, bh, fc=color, ec='none', zorder=3))
    def board(x, y, s):   # a small go board
        box(x, y, s, s, '#F3E2B8', '#8A6D3B', .7, .25, z=3); m = .6; g = (s - 2 * m) / 5
        for i in range(6): line([(x + m + i * g, y + m), (x + m + i * g, y + s - m)], '#8A6D3B', .35, 3); line([(x + m, y + m + i * g), (x + s - m, y + m + i * g)], '#8A6D3B', .35, 3)
        for (i, j), c in {(1, 1): 'k', (3, 1): 'w', (2, 2): 'k', (3, 2): 'w', (1, 3): 'w', (2, 3): 'k', (4, 3): 'k', (3, 4): 'w', (4, 1): 'k', (1, 4): 'w'}.items():
            ax.add_patch(Circle((x + m + i * g, y + m + j * g), .43 * g, fc='#20262E' if c == 'k' else 'white', ec='#20262E', lw=.5, zorder=4))

    # ---------------------------------------------------------------- input
    IY0, IY1 = 1.0, 10.2; box(1, IY0, W - 2, IY1 - IY0, '#F7F8FA', '#C3CAD3', 1.0, 1.0, z=1)
    for k in (2, 1): box(2.8 + .75 * k, 2.9 - .6 * k, 6.0, 6.0, '#EFE6CF', '#B79F6E', .6, .25, z=2)
    board(2.8, 2.9, 6.0)
    T(12.6, 3.3, L('Input: one question', '輸入：一道題目'), 8.6, True, ha='left', maxw=60)
    T(12.6, 5.75, L('5, 10, 15 or 20 game records (SGF) of one anonymous player, who plays the same colour in all of them.',
                    '同一位匿名玩家的 5、10、15 或 20 局棋譜（SGF），每一局都執同一種顏色。'), 7.2, ha='left', maxw=65)
    T(12.6, 7.75, L('Each record holds the player\'s own moves and the moves of an anonymous opponent.', '每局棋譜包含玩家本人的著手，以及一位匿名對手的著手。'), 7.2, ha='left', maxw=65)

    RY0, RY1 = 14.6, 55.0; AX0, AX1, BX0, BX1 = 1.0, 28.0, 30.0, 79.0
    arrow([(14.5, IY1), (14.5, RY0)]); T(15.4, (IY1 + RY0) / 2, L('all moves of every game', '每局雙方的全部著手'), 6.6, color=GREY, ha='left', maxw=13)
    arrow([(44.8, IY1), (44.8, RY0)]); T(45.7, (IY1 + RY0) / 2, L('the opponent\'s moves of every game', '每局對手一方的著手'), 6.6, color=GREY, ha='left', maxw=30)

    # ---------------------------------------------------------------- (a) move content
    box(AX0, RY0, AX1 - AX0, RY1 - RY0, '#F6F9FC', '#B5C3D3', 1.0, 1.0, z=1)
    T(AX0 + 1.4, RY0 + 2.2, L('(a) Move-content evidence', '(a) 棋的內容'), 8.4, True, ha='left', maxw=24.4)
    x0, x1 = AX0 + 1.2, AX1 - 1.2; y = RY0 + 4.6
    for name, desc in ((L(('KataGo', 'main net'), ('KataGo', '主網路')), L(('policy, win rate and', 'score of every move'), ('每一手的 policy、', '勝率與目數'))),
                       (L(('KataGo', 'human-SL net'), ('KataGo', '人類棋風網路')), L(('likelihood of each move at', '11 rank profiles (15k–7d)'), ('實際落子在 11 個段位', '設定（15k–7d）下的似然'))),
                       (L(('CNN', 'SE-ResNet'), ('CNN', 'SE-ResNet')), L(('per-move logits over', 'the 10 ranks'), ('逐手的 10 級 logits',)))):
        slab(x0, y, x1 - x0, 4.5, 8.8, name, desc, SLATE, SLATE_L); y += 5.0
    ys = y - .5; gw = (x1 - x0 - .8) / 2; gx = (x0, x0 + gw + .8); gy = RY1 - 15.0; yb = ys + 1.7
    line([(14.5, ys), (14.5, yb)]); line([(gx[0] + gw / 2, yb), (gx[1] + gw / 2, yb)])
    for k in (0, 1): arrow([(gx[k] + gw / 2, yb), (gx[k] + gw / 2, gy)])
    T(14.5, yb + 1.25, L('one feature row', '每局一列'), 6.4, color=GREY, maxw=gw - 1); T(14.5, yb + 2.45, L('per game', '特徵'), 6.4, color=GREY, maxw=gw - 1)
    for k, (c, cl, side, nf, cap, vals) in enumerate(((BLUE, BLUE_L, L('player side', '本人側'), L('349 features', '349 個特徵'), L(('own side', 'posterior', 'acc. 39%'), ('本人側', '段位後驗', '單局 39%')), (1, 2, 4, 7, 11, 9, 6, 3, 2, 1)),
                                                      (GREEN, GREEN_L, L('opponent side', '對手側'), L('70 features', '70 個特徵'), L(('opp. side', 'posterior', 'acc. 33%'), ('對手側', '段位後驗', '單局 33%')), (2, 3, 5, 7, 8, 8, 6, 4, 3, 2)))):
        box(gx[k], gy, gw, 7.4, cl, c, 1.0)
        TL(gx[k] + gw / 2, gy + 3.7, [('LightGBM', 7.2, True, INK), (side, 6.8, False, INK), (nf, 6.8, False, INK), (L('5-fold by player', '按玩家 5 折'), 6.3, False, GREY)], maxw=gw - .6)
        hx = gx[k] + .5; arrow([(hx + 2.3, gy + 7.4), (hx + 2.3, RY1 - 5.6)]); hist(hx, RY1 - 5.6, 4.6, 4.2, vals, c)
        TL(hx + 5.2, RY1 - 3.5, [(cap[0], 6.3, True, c), (cap[1], 6.3, False, INK), (cap[2], 6.3, False, INK)], ha='left', maxw=gw - 5.6)
        arrow([(hx + 2.3, RY1 - 1.4), (hx + 2.3, RY1 + 4.2)], c)

    # ---------------------------------------------------------------- (b) opponent identity
    box(BX0, RY0, BX1 - BX0, RY1 - RY0, '#FFF8F0', '#E3A56E', 1.4, 1.0, z=1)
    T(BX0 + 1.4, RY0 + 2.2, L('(b) Opponent-identity channel', '(b) 對手身分通道'), 8.4, True, ha='left', maxw=30)
    s = L('main contribution', '主要貢獻'); pw = tw(s, 6.4, True) + 1.6; box(BX1 - 1.2 - pw, RY0 + 1.1, pw, 2.2, ORANGE, ORANGE, .5, 1.1); T(BX1 - 1.2 - pw / 2, RY0 + 2.2, s, 6.4, True, 'white')
    for i, s in enumerate(L(('Five recognisers tell which of the 8,007 training players the opponent is. They are trained on',
                             'player IDs only (no rank labels; networks with a CosFace loss), cross-fitted in 5 folds by game.'),
                            ('五個辨識器判斷對手是 8,007 位訓練玩家中的哪一位。訓練只用 player_id', '（不用段位標籤；網路用 CosFace 損失），並按棋局分 5 折交叉擬合。'))):
        T(BX0 + 1.4, RY0 + 4.5 + 1.55 * i, s, 6.5, color=GREY, ha='left', maxw=BX1 - BX0 - 2.8)
    sx0, sx1 = BX0 + 1.2, BX0 + 28.6; sy = RY0 + 8.6; cx0, cx1 = sx1 + 2.6, BX1 - 1.2; bus = sx1 + 1.15
    T(sx1 - 2.05, sy - .85, L('top-1', '辨識率'), 6.0, color=GREY, maxw=4)
    rec = ((L(('Opening', 'net t2'), ('開局網路', 't2')), L(('first 40 moves:', 'board coordinates, colour'), ('前 40 手：', '絕對座標、執色')), '30%'),
           (L(('Opening', 'net t5'), ('開局網路', 't5')), L(('first 40 moves: + shift,', 'line height, 3×3 shape'), ('前 40 手：另加位移、', '線高、3×3 棋形')), '31%'),
           (L(('Mid-game', 'naive Bayes'), ('中盤', '樸素貝氏')), L(('moves 41–240: counts of', 'local shape codes'), ('第 41–240 手：', '局部棋形的頻率表')), '–'),
           (L(('Mid-game', 'net m1'), ('中盤網路', 'm1')), L(('moves 41–240: 9×9 board', 'patch around each move'), ('第 41–240 手：以落點', '為中心的 9×9 局部棋盤')), '26%'),
           (L(('Whole-game', 'net m2'), ('全局網路', 'm2')), L(('moves 3–320: 9×9 patches', '+ last-four-move marks'), ('第 3–320 手：9×9 局部', '棋盤＋最近四手標記')), '55%'))
    yc = []
    for name, desc, acc in rec: slab(sx0, sy, sx1 - sx0, 4.4, 8.6, name, desc, ORANGE, ORANGE_L, acc); yc.append(sy + 2.2); sy += 4.9
    for v in yc[1:]: line([(sx1, v), (bus, v)])
    line([(bus, yc[0]), (bus, yc[-1])]); arrow([(sx1, yc[0]), (cx0, yc[0])])
    ny = sy + .5; box(sx0, ny, sx1 - sx0, RY1 - 1.2 - ny, 'white', '#D9A679', .8, .6, ls=(0, (3, 2)))
    TL(sx0 + .8, (ny + RY1 - 1.2) / 2, [(s, 6.3, i == 0 and False, GREY) for i, s in enumerate(L(
        ('Leak control (double cross-fitting): the recognisers', 'are fitted by game fold, the rank evidence by player', 'fold; checked by pair-memory and increment-transfer tests.'),
        ('防止洩漏（雙重交叉擬合）：辨識器按棋局分折，', '段位證據按玩家分折；另以配對記憶與增量轉移', '兩項檢查把關。')))], ha='left', maxw=sx1 - sx0 - 1.4)
    cw = cx1 - cx0; fy = yc[0] - 2.7; box(cx0, fy, cw, 5.4, ORANGE_L, ORANGE, 1.0)
    TL(cx0 + cw / 2, fy + 2.7, [(L('Log-posterior fusion', '對數後驗融合'), 7.2, True, INK), (L('11 params; m2: 4 symmetries', '11 個參數；m2 平均 4 個對稱'), 6.6, False, INK)], maxw=cw - .6)
    ky = fy + 10.0; arrow([(cx0 + 2.2, fy + 5.4), (cx0 + 2.2, ky)])
    TL(cx0 + 3.2, (fy + 5.4 + ky) / 2, [(L('posterior over the 8,007', '對手是 8,007 位訓練玩家'), 6.4, False, INK), (L('training players', '中哪一位的後驗'), 6.4, False, INK), (L('top-1 accuracy 62%', '單局辨識率 62%'), 6.4, True, ORANGE)], ha='left', maxw=cw - 3.4)
    box(cx0, ky, cw, 8.0, 'white', ORANGE, 1.0)
    TL(cx0 + cw / 2, ky + 4.0, [(L('37 identity-to-rank features', '由身分到段位的 37 個特徵'), 6.7, True, INK), (L('rank mass of candidates (12)', '候選人的段位分布（12）'), 6.4, False, INK),
                                (L('ranks of their opponents (11)', '候選人歷來對手的段位（11）'), 6.4, False, INK), (L('same, split by game role (12)', '同上，依對局角色分開（12）'), 6.4, False, INK),
                                (L('handicap, colour (2)', '讓子、執色（2）'), 6.4, False, INK)], maxw=cw - .5)
    gy2 = ky + 9.9; arrow([(cx0 + cw / 2, ky + 8.0), (cx0 + cw / 2, gy2)]); box(cx0, gy2, cw, 4.6, ORANGE_L, ORANGE, 1.0)
    TL(cx0 + cw / 2, gy2 + 2.3, [('LightGBM', 7.2, True, INK), (L('5-fold by player, 3 seeds', '按玩家 5 折、3 個種子'), 6.3, False, GREY)], maxw=cw - .6)
    hx = cx0 + 1.6; arrow([(hx + 2.3, gy2 + 4.6), (hx + 2.3, RY1 - 5.6)]); hist(hx, RY1 - 5.6, 4.6, 4.2, (.5, 1, 2, 5, 12, 7, 3, 1.5, 1, .5), ORANGE)
    cap = L(('identity', 'posterior', 'acc. 42%'), ('對手身分', '段位後驗', '單局 42%'))
    TL(hx + 5.2, RY1 - 3.5, [(cap[0], 6.3, True, ORANGE), (cap[1], 6.3, False, INK), (cap[2], 6.3, False, INK)], ha='left', maxw=cw - 7)
    arrow([(hx + 2.3, RY1 - 1.4), (hx + 2.3, RY1 + 4.2)], ORANGE)
    T(41.5, RY1 + 2.1, L('three rank posteriors (10 classes) for every game', '每一局各有三條 10 級的段位後驗'), 6.6, color=GREY, maxw=36)

    # ---------------------------------------------------------------- (c) question-level models
    CY0 = RY1 + 4.2; CY1 = H - 1.0; qx0, qx1 = 2.2, W - 2.2; box(1, CY0, W - 2, CY1 - CY0, '#F8F6FD', '#B3A6DA', 1.0, 1.0, z=1)
    T(2.4, CY0 + 2.2, L('(c) Question-level models: n games → one rank', '(c) 題目模型：n 局棋 → 一個段位'), 8.4, True, ha='left', maxw=60)
    ty = CY0 + 4.2; box(qx0, ty, qx1 - qx0, 4.6, 'white', '#B3A6DA', .8)
    TL(qx0 + .9, ty + 2.3, [(L('per-game evidence × n games', '每局的證據 × n 局'), 6.6, True, INK), (L('(training prior removed first)', '（聚合前先去掉訓練先驗）'), 6.3, False, GREY)], ha='left', maxw=18.0)
    hs = ((3, 5, 4), (5, 4, 6), (4, 6, 3), (6, 3, 5), (4, 5, 6), (5, 3, 4)); tx = qx0 + 20.4
    for i, hh in enumerate(hs):
        if i == 4: T(tx + 1.2, ty + 2.3, '···', 8, True, GREY); tx += 2.6
        box(tx, ty + .8, 3.4, 3.0, '#F4F2FB', PURPLE, .7, .3)
        for j, (v, c) in enumerate(zip(hh, (BLUE, GREEN, ORANGE))): ax.add_patch(Rectangle((tx + .5 + j * .85, ty + 3.4 - v * .36), .7, v * .36, fc=c, ec='none', zorder=4))
        tx += 3.9
    lx = tx + 1.6
    for c, s in ((BLUE, L('own side', '本人側')), (GREEN, L('opponent side', '對手側')), (ORANGE, L('opponent identity', '對手身分'))):
        ax.add_patch(Rectangle((lx, ty + 1.75), 1.1, 1.1, fc=c, ec='none', zorder=4)); T(lx + 1.6, ty + 2.3, s, 6.4, ha='left'); lx += 1.6 + tw(s, 6.4) + 1.6
    fits.append(('legend', lx - 1.6, qx1 - .4))
    my = ty + 7.0; mw = (qx1 - qx0 - 3.6) / 3; by = my + 10.2
    mods = ((L('Question GBM', '題目 GBM'), L(('LightGBM on 169 aggregated', 'question-level features'), ('LightGBM，169 個', '題目層級的彙總特徵')), '× 0.4'),
            (L('Set Transformer', '集合式 Transformer'), L(('one token per game; 2 layers × 96,', 'attention pooling'), ('每局一個 token；2 層 × 96 維、', '注意力池化')), '× 0.3'),
            (L('Multi-task Set Transformer', '多任務集合式 Transformer'), L(('classification + contrastive', '+ rank-regression losses'), ('分類＋對比學習', '＋段位迴歸')), '× 0.3'))
    for i, (name, desc, wgt) in enumerate(mods):
        mx = qx0 + i * (mw + 1.8); xc = mx + mw / 2; arrow([(xc, ty + 4.6), (xc, my)]); box(mx, my, mw, 7.2, PURPLE_L, PURPLE, 1.0)
        TL(xc, my + 3.6, [(name, 7.4, True, INK)] + [(s, 6.6, False, INK) for s in desc], maxw=mw - .6)
        arrow([(xc, my + 7.2), (xc, by)], PURPLE); T(xc + .9, (my + 7.2 + by) / 2, wgt, 7.4, True, PURPLE, ha='left')
    box(qx0, by, qx1 - qx0, 4.8, 'white', PURPLE, 1.0)
    TL((qx0 + qx1) / 2, by + 2.4, [(L('Weighted blend of the three model families', '三個模型族的加權混合'), 7.4, True, INK),
                                    (L('averaged over 5 training-data settings (weights 1 : 2 : 1 : 1 : 1); three of them also average 2 test-time extractions',
                                       '對五組訓練資料設定加權平均（權重 1 : 2 : 1 : 1 : 1；其中三組再平均兩次測試端抽取）'), 6.6, False, INK)], maxw=qx1 - qx0 - 1)
    dy = by + 7.0; dw = 43.0; arrow([(qx0 + dw / 2, by + 4.8), (qx0 + dw / 2, dy)]); box(qx0, dy, dw, 6.6, PURPLE_L, PURPLE, 1.0)
    TL(qx0 + dw / 2, dy + 3.3, [(L('Expected-score decision', '期望得分決策'), 7.4, True, INK),
                                (L('pick the rank k that maximises  P(k) + e⁻¹ · [ P(k−1) + P(k+1) ]', '取使  P(k) + e⁻¹ · [ P(k−1) + P(k+1) ]  最大的段位 k'), 6.8, False, INK),
                                (L('scoring rule: 1 if exact, e⁻¹ ≈ 0.37 if one rank off', '評分規則：完全答對 1 分，差一級 e⁻¹ ≈ 0.37 分'), 6.3, False, GREY)], maxw=dw - 1)
    ox0 = qx0 + dw + 3.4; cwid = (qx1 - ox0) / 10; oy = dy + 3.0; arrow([(qx0 + dw, oy + 1.4), (ox0, oy + 1.4)])
    T((ox0 + qx1) / 2, dy + 1.5, L('Predicted rank', '預測的段位'), 7.4, True, maxw=qx1 - ox0)
    for i, s in enumerate(('D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D')):
        on = s == '2D'; ax.add_patch(Rectangle((ox0 + i * cwid, oy), cwid, 2.8, fc=PURPLE if on else 'white', ec=PURPLE, lw=.8, zorder=3)); T(ox0 + (i + .5) * cwid, oy + 1.4, s, 6.4, on, 'white' if on else INK, maxw=cwid - .2)

    bad = [(s, round(w, 1), m) for s, w, m in fits if w > m]
    if bad: sys.exit(f'{lang}: text does not fit: {bad}')
    print(f'{lang}: {len(fits)} texts checked; tightest margins: ' + ', '.join(f'{m - w:.1f}' for s, w, m in sorted(fits, key=lambda t: t[2] - t[1])[:5]))
    return fig


if __name__ == '__main__':
    plt.rcParams['svg.fonttype'] = 'path'; f = draw('en')
    for ext in ('png', 'svg', 'pdf'): f.savefig(f'{OUT}/architecture_en.{ext}', dpi=300, facecolor='white')
    plt.close(f); plt.rcParams['svg.fonttype'] = 'none'; f = draw('zh'); f.savefig(f'{OUT}/architecture_zh.svg', facecolor='white')
    have = sorted({x.name for x in fontManager.ttflist} & set(CJK))
    if have: f.savefig(f'{OUT}/architecture_zh.png', dpi=300, facecolor='white'); print(f'architecture_zh.png written with {have[0]}')
    else: print('no CJK font on this machine: architecture_zh.png skipped (the SVG is drawn with the viewer\'s font)')
