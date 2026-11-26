"""One-page status: training curves (runs/dashboard.png), running jobs with ETA, chain states, GPU/memory, leaderboard scores -> runs/STATUS.md.
  python src/dashboard.py            (once)      scripts/dash.sh (tmux loop, every 2 min)
Open runs/STATUS.md with the VS Code Markdown preview (Ctrl+Shift+V)."""
import glob, json, os, re, subprocess, sys, time, datetime
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
_cjk = [f.name for f in fm.fontManager.ttflist if 'CJK' in f.name]
plt.rcParams['font.family'] = [_cjk[0]] + ['DejaVu Sans'] if _cjk else ['DejaVu Sans']  # fonts-noto-cjk for the Chinese labels
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); R = os.path.join(ROOT, 'runs')
# validated default palette (dataviz skill, light surface): fixed slot per model, never cycled
SLOT = {'v5_policy': '#2a78d6', 'v6_policy': '#eb6834', 'v7_bt': '#1baf7a', 'hsl1': '#eda100', 'e18r_policy1': '#e87ba4', 'v4_libs_ema': '#008300'}
LABEL = {'v5_policy': 'v5（160×12，提交用）', 'v6_policy': 'v6（192×16）', 'v7_bt': 'v7（v6 + BT 棋力頭）', 'hsl1': 'humanSL 微調', 'e18r_policy1': 'e18r（128×10）', 'v4_libs_ema': 'v4'}
SURF, INK, INK2, GRID = '#fcfcfb', '#1a1a19', '#5f5e58', '#e6e5e0'


def sh(cmd):
    try: return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as e: return f'({e})'


def hist(name):
    f = os.path.join(R, name, 'history.csv')
    if not os.path.exists(f): return None
    h = pd.read_csv(f); h = h.loc[:, ~h.columns.astype(str).str.startswith('Unnamed')]
    if 'val_score_argmax' not in h and 'val_q_score_argmax' in h: h['val_score_argmax'] = h['val_q_score_argmax']
    return h if 'val_score_argmax' in h and len(h) else None


def curves(out):
    runs = [(n, hist(n)) for n in SLOT]; runs = [(n, h) for n, h in runs if h is not None]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), dpi=130, facecolor=SURF)
    for ax, col, title in zip(axes, ['val_score_argmax', 'train_loss'], ['驗證題分數（argmax，1,500 題）', '訓練 loss']):
        ax.set_facecolor(SURF)
        for n, h in runs:
            if col not in h: continue
            x, y = h['epoch'].values, h[col].values; ax.plot(x, y, color=SLOT[n], lw=2, marker='o', ms=3.5, label=LABEL[n])
            ax.annotate(f'{LABEL[n].split("（")[0]} {y[-1]:.3f}' if col == 'val_score_argmax' else LABEL[n].split('（')[0], (x[-1], y[-1]), xytext=(5, 0), textcoords='offset points', fontsize=8, color=INK, va='center')
        ax.set_title(title, fontsize=11, color=INK, loc='left'); ax.set_xlabel('epoch', color=INK2); ax.grid(color=GRID, lw=0.8); ax.tick_params(colors=INK2, labelsize=8)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'): ax.spines[s].set_color(GRID)
        ax.legend(fontsize=8, frameon=False, loc='lower right' if col == 'val_score_argmax' else 'upper right')
    fig.tight_layout(); fig.savefig(out, facecolor=SURF); plt.close(fig)
    return runs


def progress(name, outfile):
    """last progress line of a trainer -> dict(epoch, step, steps, pos_s, eta)"""
    f = os.path.join(R, name, 'log.txt')  # the trainer's own log (the tee'd *.out files lag behind grep's pipe buffer)
    if not os.path.exists(f): f = os.path.join(R, outfile)
    if not os.path.exists(f): return None
    lines = sh(f"grep -E '^ *ep[0-9]+ step' {f} | tail -n 1"); m = re.search(r'ep(\d+) step (\d+)/(\d+).*?(\d+) pos/s', lines)
    if not m: return None
    ep, st, steps, ps = map(int, m.groups()); h = hist(name); args = json.load(open(os.path.join(R, name, 'args.json'))) if os.path.exists(os.path.join(R, name, 'args.json')) else {}
    epochs = int(args.get('epochs', 0)); mpe = float(h['minutes'].median()) if h is not None and 'minutes' in h else None  # median: a paused epoch would inflate the mean
    alive = sh(f"pgrep -f 'python -I src/(hsl_)?train\\.py --name {name}( |$)' | head -1"); done = bool(h is not None and epochs and int(h['epoch'].max()) >= epochs); eta = ''  # the pattern text itself cannot match its own shell
    if mpe and epochs and alive and not done: eta = f'約 {((epochs - ep) + 1 - st / steps) * mpe / 60:.1f} 小時後結束（每 epoch {mpe:.0f} 分）'
    return dict(epoch=ep, epochs=epochs, step=st, steps=steps, pos_s=ps, eta=eta, alive=bool(alive), done=done)


def main():
    out_png = os.path.join(R, 'dashboard.png'); runs = curves(out_png)
    now = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'); gpu = sh('nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader'); mem = sh("awk '{printf \"%.0f GiB / 120 GiB\", $1/2^30}' /sys/fs/cgroup/memory.current")
    L = [f'# 狀態儀表板　{now}', '', f'GPU：{gpu}　記憶體：{mem}　（每 2 分鐘更新；`scripts/dash.sh`）', '', '![訓練曲線](dashboard.png)', '', '## 訓練中 / 已完成的模型', '', '| 模型 | 進度 | 速度 | 預計 | 最佳驗證分數 | 狀態 |', '|---|---|---|---|---|---|']
    for n, h in runs:
        p = progress(n, f'{n}.out'); best = h['val_score_argmax'].max(); be = int(h.loc[h['val_score_argmax'].idxmax(), 'epoch'])
        if p is None: L.append(f'| {LABEL[n]} | {len(h)} epochs | | | {best:.4f}（ep{be}） | 已完成 |'); continue
        state = '已完成' if p['done'] else ('訓練中' if p['alive'] else '**停止**（未完成）')
        L.append(f'| {LABEL[n]} | ep {p["epoch"]}/{p["epochs"]}，step {p["step"]}/{p["steps"]} | {p["pos_s"]} 局面/s | {p["eta"]} | {best:.4f}（ep{be}） | {state} |')
    L += ['', '## 接力中的工作（tmux 視窗）', '', '| 工作 | 最後一行 |', '|---|---|']
    for w, f, done in [('roundC：KataGo 第 C 輪，每人補到 10/15/20 局', 'chain_round_c.out', 'ROUND_C3_DONE'), ('c3sub：C3 資料 → 5 條管線 + 對手通道 → 題目模型 → submission_c3.csv', 'chain_c3_sub.out', 'C3SUB_DONE'), ('test2：測試集第二次 KataGo 抽取 → C3 管線預測', 'chain_test2.out', 'TEST2_DONE'), ('qsetsub：題目級集合模型（C3/C1/固定對稱管線）→ submission_qs.csv', 'chain_qset_sub.out', 'QSET_SUB_DONE'), ('roundD：KataGo 第 D 輪，每人補到 30/40 局', 'chain_round_d.out', 'ROUND_D2_DONE'), ('　└ D1 階段 KataGo 進度', 'kata_D1.out', 'ROUND_D1_DONE@chain_round_d.out'), ('　└ D2 階段 KataGo 進度', 'kata_D2.out', 'ROUND_D2_DONE@chain_round_d.out'), ('dxD1：D1 資料 → 5 條管線 + 對手通道 → 對 C3 配對比較 → submission_d1.csv', 'chain_dx_D1.out', 'D1SUB_DONE'), ('dqD1：D1 管線的集合模型 → submission_d1q.csv', 'chain_dx_qset_D1.out', 'D1QSET_DONE'), ('dxD2：D2 資料 → 同上 → submission_d2.csv', 'chain_dx_D2.out', 'D2SUB_DONE'), ('dqD2：D2 管線的集合模型 → submission_d2q.csv', 'chain_dx_qset_D2.out', 'D2QSET_DONE')]:
        p = os.path.join(R, f); last = sh(f"tail -c 2000 {p} | tr '\\r' '\\n' | grep -vE '^\\s*$' | tail -n 1 | cut -c1-110") if os.path.exists(p) else '（尚未開始）'
        dp = os.path.join(R, done.split('@')[1]) if '@' in done else p; done = done.split('@')[0]   # 'MARKER@file': the marker is looked up in another log
        flag = '✅ ' if os.path.exists(dp) and done in open(dp, errors='replace').read() else ''
        L.append(f'| {w} | {flag}`{last.replace("|", "/")}` |')
    sc = os.path.join(ROOT, 'submissions', 'scores.csv')
    if os.path.exists(sc):
        d = pd.read_csv(sc); L += ['', '## 公開榜分數（排名看最後一次上傳）', '', '| 時間 | 檔案 | 公開分數 | 名次 | 說明 |', '|---|---|---|---|---|']
        for _, r in d.iterrows(): L.append(f'| {r["date"]} | `{os.path.basename(r["file"])}` | **{r["public_score"]:.4f}** | {r["rank"]}/{r["teams"]} | {r["note"]} |')
    for title, f, n in [('最新：全部手數對照（allmoves）', 'allmoves.out', 14), ('最新：v6 對 v5（v6stack）', 'chain_v6stack.out', 12), ('最新：humanSL 特徵對 v5（hslstack）', 'chain_hsl_stack.out', 12), ('最新：v7 對 v5/v6（v7stack）', 'chain_v7stack.out', 16), ('最新：C 輪新 stacker 對舊（roundCstack）', 'chain_round_c_stack.out', 16), ('最新：逐手 Transformer 特徵對 v5（seqstack）', 'chain_seq_stack.out', 12)]:
        p = os.path.join(R, f)
        if os.path.exists(p):
            body = sh(f"grep -E 'base|a0\\+|v0\\+|h0\\+|w0\\+|c0\\+|d0\\+|s0\\+|fa0|fixed|seed|single game' {p} | tail -n {n} | cut -c1-150")
            if body: L += ['', f'## {title}', '', '```', body, '```']
    L += ['', '說明：驗證題分數是訓練中每個 epoch 用 1,500 題（1–4 局）算的官方指標，標準誤約 0.01，只用來看趨勢；最終分數要看 PLAN 的 3,411 題模擬。']
    open(os.path.join(R, 'STATUS.md'), 'w').write('\n'.join(L) + '\n'); print('written', os.path.join(R, 'STATUS.md'), now)


if __name__ == '__main__':
    main()
