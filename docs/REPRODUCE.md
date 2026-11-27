# 重現指南

本文件說明如何在自己的機器上，由官方資料重現最後上傳的 `submission_d1qr5.csv`（私有榜 0.8238）。shell 腳本會自己切換到專案根目錄，Python 程式請在專案根目錄執行；Python 使用目前啟用的環境，也可以用環境變數 `PYTHON` 指定直譯器。以下指令都在專案根目錄執行。

## 1. 需求

| 項目 | 我們使用的環境 | 說明 |
|---|---|---|
| 作業系統 | Ubuntu 24.04 | KataGo 使用 Linux x64 的 CUDA 版 |
| GPU | 1 × NVIDIA L40S（48 GB），CUDA 12.6 | KataGo 抽取最多約 20 GB；全局辨識網路 m2 約 14–18 GB；CNN 約 8–13 GB |
| CPU、記憶體 | 14 核、120 GB | |
| 磁碟 | 約 80 GB | 資料、特徵、模型與各次建置的預測檔 |
| Python | 3.12 | 套件與版本見 `requirements.txt` |

## 2. 取得程式碼與資料

```bash
git clone https://github.com/joshua12390902/aicup2026-go.git && cd aicup2026-go
mkdir -p runs tests data_raw/v11
# 官方訓練集 v1.1
curl -L -o data_raw/v11/aicup2026_go_training_v1.1.tar.xz \
  https://github.com/AILAB-NDHU/aicup2026-go-dataset/releases/download/v1.1/aicup2026_go_training_v1.1.tar.xz
(cd data_raw/v11 && tar xf aicup2026_go_training_v1.1.tar.xz)      # → data_raw/v11/training/train_*.csv
# 官方測試題 rank_prediction_test_public.csv、rank_prediction_test_private.csv（由 AI CUP 競賽平台下載）放到 tests/
```

## 3. 建立環境

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
bash scripts/setup_katago.sh      # 下載 KataGo v1.18.2 與兩個網路到 katago/、解開 AppImage，最後印出 KataGo 的版本
```

KataGo 使用 PyTorch 安裝的 cuDNN、cuBLAS（`site-packages/nvidia/`），所以要先裝好 CUDA 版的 PyTorch。

## 4. 只驗證最後一步（不需重新訓練）

最後的答案由 48 個題目模型的測試預測檔混合而成。這些檔案與上傳的答案檔存放在私有的 Hugging Face repo `penyi/aicup2026-go-artifacts`（由競賽資料導出，不公開；主辦單位需要時我們提供存取權限）。下載需要 `huggingface_hub`（`pip install huggingface_hub`，提供 `hf` 指令）。取得權限後只需下載約 5 MB：

```bash
hf auth login
hf download penyi/aicup2026-go-artifacts --local-dir . \
  --include 'outputs/predictions/submission_agg_gbmR*_probs.npz' \
  --include 'outputs/predictions/submission_qsetR*_probs.npz' \
  --include 'submissions/2026-11-21_pub0.8427_d1qr5_*.csv'
python -I scripts/verify_final_submission.py
```

`verify_final_submission.py` 依最後版本的混合權重（`experiments/make_blend_w3.py`）由 48 個檔重組答案，與上傳的檔案逐題比對。我們在一個只放了程式碼與這些下載檔的全新目錄中照此執行，800 題全部相同（上傳檔 md5 `deb01d1e4e8650f150517933ba86736c`）。

## 5. 從保存的權重與特徵接續

同一個 repo 保存了全部模型權重、KataGo 與 CNN 特徵和各次建置的預測檔（約 78 GB）。全部下載後重建原本的符號連結：

```bash
hf download penyi/aicup2026-go-artifacts --local-dir . --exclude README.md --exclude .gitattributes   # 不覆蓋本 repo 的 README
while IFS=$'\t' read -r link target; do ln -sfn "$target" "$link"; done < SYMLINKS.tsv
```

建置腳本在專案根目錄讀寫 `submission_*.csv` 與 `*_probs.npz`，下載的預測檔則在 `outputs/predictions/`。要從中間某一步接著跑，先把該步要讀的檔移回根目錄。

## 6. 從頭重現

建置鏈是開發期間逐版累積的，從頭重現要依序重跑各版本；我們沒有在另一台機器上從頭重跑整條流程（約 150 GPU 小時），最後一步已在全新目錄中驗證（第 4 節）。

各步驟依序執行，括號內是 `docs/RUNBOOK.md` 裡對應的小節（參數與當時的說明）。串接腳本靠前一步紀錄檔裡的完成標記等待，所以紀錄檔照下面的檔名輸出；全部的等待條件列在本節最後的表。第 3 步起的指令假設已 `export AICUP_PROC=$PWD/data_proc/v11`（shell 腳本會自己設定）。

1. **前處理**：解析棋譜並按玩家切出驗證玩家（RUNBOOK §4）。
   ```bash
   python -I src/parse_sgf.py --raw data_raw/v11/training          # → data_proc/
   python -I src/make_split.py                                     # 15% 驗證玩家與模擬題 → data_proc/split.npz
   python -I src/parse_sgf.py --raw data_raw/v11/training --out data_proc/v11 && cp data_proc/split.npz data_proc/v11/
   ```
   開發初期先用過資料集 v1.0，它的下載網址已失效。v1.1 只多了讓子標記、列順序相同；我們確認過由 v1.1 切出的驗證玩家與模擬題，和當時的 `split.npz` 逐元素相同。
2. **訓練棋局的 KataGo 特徵：A、B 輪與固定對稱重抽**（RUNBOOK §3）。
   ```bash
   mkdir -p logs data_proc/exp
   bash scripts/rebuild_round_a.sh > logs/round_a.log 2>&1         # A 輪：每位玩家 4 局（31,991 局）
   bash scripts/chain_round_b.sh > logs/round_b.log 2>&1           # B 輪：驗證玩家各加 10 局、每位玩家各加 2 局（A、B 合計 55,706 局）
   python -I -c "import pandas as pd; pd.concat([pd.read_pickle(f'data_proc/kata_games{t}.pkl')[['key']] for t in ('A', 'B_val', 'B_tr')], ignore_index=True).to_pickle('data_proc/exp/keys_all.pkl')"
   bash scripts/tmux_jobs.sh fix                                   # 同一批 55,706 局以固定對稱重抽 → data_proc/kataF；紀錄 runs/kataF.out，最後寫入 FIX_EXTRACT_DONE
   ```
   `keys_all.pkl` 是 A、B_val、B_tr 三張表的棋局鍵依序串接（也就是 `cv_AB_v5` 的列順序），固定對稱的表照這個順序排列。產生它的程式沒有保留；上面那行重建的檔與原檔逐位元組相同。`tmux_jobs.sh fix` 在 tmux 的 `fix` 視窗裡執行抽取；不用 tmux 時，直接執行腳本中 `fix)` 那一行的指令。各輪的串接腳本在抽完後以 `src/stack_features.py` 建出每局特徵表（`data_proc/kata_games<輪>.pkl`）。C、D 輪每個階段都要算 CNN 的 logits，D 輪還要等以 C3 組做的測試棋局第二次抽取，所以排在第 5 步。
3. **CNN 與 A、B 輪的每局 logits**（RUNBOOK §4）。
   ```bash
   bash scripts/chain_v5.sh > runs/chain_v5.out 2>&1              # 先刪掉腳本裡等 e18r_policy1 的那一行；訓練 v5_policy，紀錄 runs/v5_policy.out
   export AICUP_PROC=$PWD/data_proc/v11
   for t in A B_val B_tr; do
     python -I src/cnn_game_logits.py --ckpt runs/v5_policy/best.pt --games data_proc/kata_games$t.pkl --out data_proc/cnn_logits_v5_$t.npz --nproc 8            # 每局 48 手（預設）：10 條基礎管線用
     python -I src/cnn_game_logits.py --ckpt runs/v5_policy/best.pt --games data_proc/kata_games$t.pkl --out data_proc/cnn_logits_v5all_$t.npz --cap 0 --nproc 8  # 全部手：C、D 輪的管線用
   done
   ```
   48 手的版本就是 `scripts/chain_stack.sh` 第三段的指令，全部手的版本是 `experiments/run_allmoves.sh` 的第一個迴圈。C、D 輪各階段的 logits 由該輪的串接腳本計算。
4. **10 條基礎管線與測試棋局的第一次抽取**（RUNBOOK §1、§2）。
   ```bash
   A="data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl"
   python -I src/stack_cv.py --name AB_v5 --table $A --cnn data_proc/cnn_logits_v5_A.npz data_proc/cnn_logits_v5_B_val.npz data_proc/cnn_logits_v5_B_tr.npz --threads 6   # cv_AB_v5（chain_stack.sh 的第三段）
   python -I src/fit_agg_gbm.py runs/cv_AB_v5 --table $A             # cv_AB_v5 的第一版題目模型（當時直接執行，沒有寫進腳本）
   bash experiments/chain_fix.sh > runs/chain_fix.out 2>&1           # 固定對稱的表 kata_gamesF.pkl（依 keys_all.pkl 的順序）與 cv_ABf_v5
   bash experiments/run_blend.sh > runs/run_blend.out 2>&1           # cv_ABf_v5 的題目模型、cv_ABr1_v5
   bash experiments/run_bag.sh > runs/run_bag.out 2>&1               # cv_ABr2–4_v5、cv_ABfr1–4_v5
   bash experiments/run_bag2.sh > runs/run_bag2.out 2>&1             # cv_ABr1–4_v5、cv_ABfr1–4_v5 的題目模型
   bash scripts/test_day.sh > runs/test_day.out 2>&1                 # 測試棋局第一次隨機對稱抽取 → data_proc/test_feats
   bash scripts/test_day_fixed.sh > runs/test_day_fixed.out 2>&1     # 測試棋局固定對稱抽取 → data_proc/test_featsF
   bash experiments/chain_opp_sub.sh > runs/chain_opp_sub.out 2>&1   # 10 條管線的對手側單局模型 cv_ABo*、cv_ABfo* 與題目模型
   ```
   10 條基礎管線是隨機對稱的 `cv_AB_v5`、`cv_ABr1–4_v5` 與固定對稱的 `cv_ABf_v5`、`cv_ABfr1–4_v5`，只差隨機種子；後 5 條就是最後混合裡的 F 組。兩支測試日腳本除了抽特徵，也用這 10 條管線的第一版題目模型（`agg_gbm_s*.txt`）出當時的答案，所以排在它們之後。`run_blend.sh`、`run_bag.sh`、`run_bag2.sh` 另外做了當時的比較（例如 `cv_ABfx_v5`、`experiments/blend_cv.py`），最後版本沒有用到。
5. **C、D 輪與其管線**（RUNBOOK §1）。
   ```bash
   python -I experiments/select_round_c.py                           # C 輪的棋局清單 keysC1–C3.pkl（每人補到 10、15、20 局）
   bash experiments/chain_round_c.sh > runs/chain_round_c.out 2>&1   # 先刪掉等 v7 logits 的那一行；每個階段：KataGo、每局特徵表、全部手的 logits
   bash experiments/chain_cx_sub.sh C1 > runs/chain_c1_sub.out 2>&1  # C1 組（每人 10 局）
   bash experiments/chain_cx_sub.sh C3 > runs/chain_c3_sub.out 2>&1  # C3 組（每人 20 局）
   bash experiments/chain_test2.sh > runs/chain_test2.out 2>&1       # 測試棋局第二次隨機對稱抽取 → data_proc/test_feats2（以 C3 組預測）
   bash experiments/chain_qset_sub.sh > runs/chain_qset_sub.out 2>&1 # C3、C1、F 組的集合模型
   python -I experiments/select_round_d.py                           # D 輪的棋局清單 keysD1–D2.pkl（每人補到 30、40 局）
   bash experiments/chain_round_d.sh > runs/chain_round_d.out 2>&1
   bash experiments/chain_dx_sub.sh D1 > runs/chain_dx_D1.out 2>&1
   bash experiments/chain_dx_sub.sh D2 > runs/chain_dx_D2.out 2>&1
   bash experiments/chain_dx_qset.sh D1 > runs/chain_dx_qset_D1.out 2>&1   # → submission_d1q.csv
   bash experiments/chain_dx_qset.sh D2 > runs/chain_dx_qset_D2.out 2>&1
   ```
   這一步產生 `submission_d1q.csv` 這一版的各組管線與預測檔，後面的建置鏈會讀它們。`chain_cx_sub.sh`、`chain_dx_sub.sh` 會等該輪的完成標記，可以和 KataGo 抽取同時啟動。
6. **身分辨識器**（RUNBOOK §1b、§1c）：
   ```bash
   export AICUP_PROC=$PWD/data_proc/v11
   mkdir -p data_proc/exp/idnet                                    # 辨識器的權重與融合結果都寫在這裡
   for k in 0 1 2 3 4; do ID_D=384 ID_LAYERS=6 python -I experiments/idnet2.py t2 40 40 5 $k; done                  # 開局網路 t2
   for k in 0 1 2 3 4; do ID_AUX=1 ID_D=384 ID_LAYERS=6 ID_CPROTO=0 python -I experiments/idnet3.py t5 40 $k; done  # 開局網路 t5
   CHECK=1 python -I experiments/nbmid_feats.py                    # 中盤局部特徵（樸素貝氏）
   python -I experiments/midnet_lib.py                             # 中盤網路 m1 的輸入（md_p240.npz）
   for k in 0 1 2 3 4; do python -I experiments/midnet.py m1L 60 $k; done                                           # 中盤網路 m1L
   python -I experiments/midnet2_lib.py                            # 全局網路 m2 的輸入（md_p320.npz）
   for k in 0 1 2 3 4; do MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96 python -I experiments/midnet2.py m2L 40 $k; done  # 全局網路 m2L
   echo M1L_ALL_DONE > runs/queue_m1L.out                          # chain_r6.sh 等的完成標記（開發時由 experiments/queues/queue_m1L.sh 寫出）
   ```
   m2 之後再訓練三個學習率週期（m2W、m2X、m2Y），每個週期由前一個週期同一折的權重起跑、再訓練 40 輪（`queue_wr.sh` 以 `MD_INIT`、`MD_FAST=1` 執行 `experiments/midnet2.py`）：
   ```bash
   cp experiments/queues/queue_wr.sh runs/                         # runs/*.sh 不進 git；佇列腳本當時在 runs/ 下執行
   for c in "m2W m2L 1 2 3 4" "m2X m2W 1 3 2 4" "m2Y m2X 1 3 2 4"; do set -- $c   # 週期、起跑的權重、建置鏈等待的兩組折
     bash runs/queue_wr.sh $1 $2 "0" > runs/queue_wr_$1_0.out 2>&1
     bash runs/queue_wr.sh $1 $2 "$3 $4" > runs/queue_wr_$1_$3$4.out 2>&1
     bash runs/queue_wr.sh $1 $2 "$5 $6" > runs/queue_wr_$1_$5$6.out 2>&1
   done
   ```
   `chain_r7.sh`、`chain_r8.sh`、`chain_r9.sh` 分別等 `runs/queue_wr_m2W_12.out` 與 `_34.out`、`runs/queue_wr_m2X_13.out` 與 `_24.out`、`runs/queue_wr_m2Y_13.out` 與 `_24.out` 裡的 `WR_DONE`，再檢查五折的權重都在。第 0 折開發時由先導試驗訓練（`experiments/queues/queue_p4v2.sh`、`queue_p4x.sh`、`queue_p4y.sh`），這裡單獨跑；開發時兩個佇列並行。`queue_wr.sh` 的第三個參數（折）不可省略：省略時一折都不訓練，卻照樣印出 `WR_DONE`。建置鏈也以較早版本的融合與 harness 結果為把關基準：第一條建置鏈 `chain_r6.sh` 的基準是較早的融合 `oid_t25nb.npz`、`oid_t25nbm12.npz` 與 harness 臂 `oid_m12r`，其中兩個融合檔是紅線檢查的輸入，必須先做出來（較早的 m1、m2 各訓練 20 輪：m1 每折 30–55 分鐘，m2 每折 1.5–2.8 GPU 小時）：
   ```bash
   python -I experiments/idnet_nbfuse.py t25nb t2:384:6,t5                                                            # → oid_t25nb.npz
   for k in 0 1 2 3 4; do python -I experiments/midnet.py m1 20 $k; done
   for k in 0 1 2 3 4; do MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96 python -I experiments/midnet2.py m2 20 $k; done
   MID=m1,m2 MID_TTA=4 python -I experiments/idnet_nbfuse.py t25nbm12 t2:384:6,t5                                    # → oid_t25nbm12.npz
   ```
   harness 臂 `oid_m12r`（RUNBOOK §1c）不是必要的：沒有它，只有 `chain_r6.sh` 裡兩個比較用的程式（`oid_cmp.py`、`r5form_cmp.py`）報錯，建置照常進行。
7. **建置鏈**：依序執行 `experiments/chain_r6.sh`（R6：m1、m2 訓練加長）、`chain_r7.sh`（R7：m2 第二個週期）、`chain_r8.sh`（R8：第三個週期，未採用）、`chain_r9.sh`（R9：第四個週期），輸出分別導到 `runs/chain_r6.out` 到 `runs/chain_r9.out`：
   ```bash
   for r in 6 7 8 9; do bash experiments/chain_r$r.sh > runs/chain_r$r.out 2>&1; done
   ```
   每條鏈融合五個辨識器、做把關檢查、在 harness 上配對比較、重建通道與題目模型。每一版以當時採用中的版本作比較基準（R8 沒有通過，所以 `chain_r9.sh` 對照 `chain_r7.sh` 的版本），也以較早版本的融合與 harness 臂為把關基準；R8 的融合與 harness 結果也是 `chain_r9.sh` 紅線與比較的輸入，所以不能跳過。`chain_r9.sh` 最後呼叫 `experiments/chain_mt_build.sh`，產生多任務集合式 Transformer 一族與最後的混合 `submission_d1qr5.csv`。
8. **驗證**：`python -I scripts/verify_final_submission.py . submission_d1qr5.csv` 檢查混合公式能重現建置寫出的檔；要和上傳檔逐題比對，需要第 4 節的 Hugging Face 檔案（`python -I scripts/verify_final_submission.py . submissions/2026-11-21_pub0.8427_d1qr5_*.csv`）。

   從頭重跑時，紀錄檔裡會出現幾個可以忽略的錯誤：它們來自只作比較或診斷用、讀取開發期間較早檔案的步驟，不影響建置。包括 `chain_r6.sh` 的 precheck 第四段（`submission_d1qu2.csv`）與 harness 臂 `oid_m12r`、`chain_qset_sub.sh`／`chain_dx_qset.sh`／`chain_dx_sub.sh` 裡和 `submission_c3x.csv` 的比較、`chain_opp_sub.sh` 的 `data_proc/fake_test` 與 `submission_blendUN.csv`。

成本：KataGo 分析約 45 小時，CNN 約 6 小時，辨識網路約 80–90 GPU 小時，四條建置鏈各約 3.5–4 小時。

從頭重跑的結果會非常接近、但不一定逐題相同：KataGo 的隨機對稱抽取不受我們的種子控制，GPU 上的神經網路訓練也不保證逐位元相同（競賽報告柒的最後一段）。要得到與上傳檔完全相同的答案，請用第 5 節保存的特徵與權重。

**串接腳本的等待條件。** 腳本以 `until` 迴圈等待前一步的紀錄檔出現完成標記（或等某個檔案出現）。重現時照表把輸出導到這些檔名（上面的指令已照做），或在對應步驟完成後寫入標記，或刪掉與重現無關的等待行。

| 腳本 | 等待的檔案與標記 | 由哪一步產生 | 重現時怎麼做 |
|---|---|---|---|
| `scripts/chain_round_b.sh` | `logs/round_a.log` 的 `ROUND_A_DONE` | `scripts/rebuild_round_a.sh` 的輸出（第 2 步） | 輸出導到 `logs/round_a.log` |
| `scripts/chain_v5.sh` | `runs/e18r_policy1.out` 的 `DONE e18r_policy1` | 較早的 CNN `e18r_policy1`，與重現無關 | 刪掉這一行（第 3 步） |
| `scripts/chain_stack.sh` | 第一段：`logs/round_a.log` 的 `ROUND_A_DONE` 與 `runs/e18r_policy1.out` 的 `DONE e18r_policy1`；第二段：`logs/round_b.log` 的 `ROUND_B_DONE`；第三段：`runs/v5_policy.out` 的 `DONE v5_policy` | 第 2、3 步；前兩段建的是 `e18r_policy1` 的管線，最後版本沒有使用 | 不需執行：第三段的指令已列在第 3、4 步 |
| `experiments/chain_fix.sh` | `runs/kataF.out` 的 `FIX_EXTRACT_DONE` | `scripts/tmux_jobs.sh` 的 `fix` 視窗（第 2 步） | 照第 2 步執行，標記由該視窗寫入 |
| `experiments/run_allmoves.sh` | `runs/test_day_fixed.out` 的 `ALL_TEST_DONE` | `scripts/test_day_fixed.sh` 本身不印這個標記（它印 `TEST_DAY_FIXED_DONE`） | 不需執行：重現只用到它的第一個迴圈，已列在第 3 步 |
| `experiments/chain_round_c.sh` | `data_proc/cnn_logits_v7all_B_tr.npz`（檔案存在即可） | 未採用的 v7 CNN | 刪掉這一行（第 5 步） |
| `experiments/chain_cx_sub.sh` | `runs/chain_round_c.out` 的 `ROUND_C1_DONE`／`ROUND_C3_DONE` | `chain_round_c.sh` 的輸出（第 5 步） | 輸出導到 `runs/chain_round_c.out` |
| `experiments/chain_round_d.sh` | `runs/chain_test2.out` 的 `TEST2_DONE` | `experiments/chain_test2.sh` 的輸出（第 5 步） | 輸出導到 `runs/chain_test2.out` |
| `experiments/chain_dx_sub.sh` | `runs/chain_round_d.out` 的 `ROUND_D1_DONE`／`ROUND_D2_DONE` | `chain_round_d.sh` 的輸出（第 5 步） | 輸出導到 `runs/chain_round_d.out` |
| `experiments/chain_dx_qset.sh` | `runs/chain_dx_<組>.out` 的 `<組>SUB_DONE`，以及 `runs/chain_qset_sub.out` 的 `QSET_SUB_DONE` | `chain_dx_sub.sh`、`chain_qset_sub.sh` 的輸出（第 5 步） | 輸出導到 `runs/chain_dx_D1.out`、`runs/chain_dx_D2.out`、`runs/chain_qset_sub.out` |
| `experiments/chain_r6.sh` | `runs/queue_m1L.out` 的 `M1L_ALL_DONE` | 開發時由 `experiments/queues/queue_m1L.sh` 寫出 | m1L、m2L 五折訓練完後寫入標記（第 6 步） |
| `experiments/chain_r7.sh` | `runs/queue_wr_m2W_12.out`、`runs/queue_wr_m2W_34.out` 的 `WR_DONE` | `queue_wr.sh m2W` 的輸出（第 6 步） | 照第 6 步的檔名輸出 |
| `experiments/chain_r8.sh` | `runs/chain_r7.out` 的 `R7_BUILT`（或 `R7 not built`）；`runs/queue_wr_m2X_13.out`、`_24.out` 的 `WR_DONE` | `chain_r7.sh` 的輸出（第 7 步）；`queue_wr.sh m2X`（第 6 步） | 照第 6、7 步的檔名輸出 |
| `experiments/chain_r9.sh` | `runs/chain_r8.out` 的 `R8_BUILT`（或 `R8 not built`，或 R8 中途停下時的 `***`）；`runs/queue_wr_m2Y_13.out`、`_24.out` 的 `WR_DONE` | `chain_r8.sh` 的輸出（第 7 步）；`queue_wr.sh m2Y`（第 6 步） | 照第 6、7 步的檔名輸出；R8 的結果也是 R9 的輸入，不能跳過 |
| `chain_r6.sh`–`chain_r9.sh` 的中段 | `runs/chain_oid_h2_<通道>.out` 的 `OID_H_CHANNEL_DONE` | 同一條鏈在背景啟動的 `experiments/chain_oid_h2.sh` | 不需處理 |
