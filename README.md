# AI CUP 2026 圍棋棋力預測（競賽二）

本 repo 是競賽程式碼的公開版本（2026-11-27 公開），含程式、設定檔、授權全文與 `docs/`。開發期間的工作紀錄（每日紀錄、技術報告、實驗日誌與審查筆記）留在不公開的開發用 repo；由競賽資料導出的模型權重、特徵與預測檔依資料條款不公開（見下文「不在 repo 內的檔案」）。主辦單位需要時可提供。

每題給同一位匿名玩家的 5／10／15／20 局棋譜（同一執色），預測他的棋力屬於 10 級中的哪一級：D、C、B、A、1D–6D。
評分：完全答對 1 分，差一級 e⁻¹ ≈ 0.368 分，其餘 0 分。公開榜與私有榜各 400 題，只有最後一次上傳列入排名。

## 成績

| | 分數 | 名次 |
|---|---|---|
| **私有榜**（2026-11-25 公布） | **0.8238** | **第 1 名** |
| 公開榜 | 0.8427 | 第 2 名 |
| 驗證估計（harness，5／10／15／20 局題等權，即與測試相同的題目組成） | 0.834 | |
| 官方 baseline（公開榜） | 0.4631 | |

最後上傳的檔案是 `submission_d1qr5.csv`（2026-11-21）。公開與私有兩份分數各在驗證估計的一個標準誤（400 題約 0.015）以內，兩者平均 0.8332。

## 方法

![系統架構](docs/figures/architecture_zh.svg)

（英文版：`docs/figures/architecture_en.png`。）

每一局棋產生三條段位證據（本人側、對手側、對手身分），題目模型再把 n 局合成一個答案。方法分三部分：

1. **棋的內容**：KataGo 逐手分析（主網路，加上人類棋風模型在 11 個段位設定下的似然）與自訓練的 CNN，整理成每局特徵；本人側（349 個特徵）與對手側（70 個）各一個 LightGBM。以現有的單局資訊，這條線再怎麼聚合也只到約 0.76：同一位玩家的棋相對於他的段位有固定的偏強或偏弱（標準差約 0.75–0.9 級）。
2. **對手身分**（主要貢獻）：測試棋局的對手大多也是訓練集裡有段位標籤的玩家，而平台配對讓雙方段位相近。五個辨識器（兩個開局網路、中盤樸素貝氏、中盤網路 m1、全局網路 m2）只用訓練集的 `player_id` 訓練，融合後單局辨識率 62%；再把「對手是誰」換成 37 個特徵（身分、段位輪廓、角色輪廓、讓子與執色），經 LightGBM 得到本人段位的證據。
3. **題目模型**：題目 GBM、集合式 Transformer、多任務集合式 Transformer，以 0.4／0.3／0.3 混合；最後選期望得分最高的段位（相鄰級也有 e⁻¹ 分）。

各部分在驗證集上的貢獻（45,972 道模擬題的平均，含約 28% 的 6–19 局題，所以和上表的 0.834 不同）：

| 設定 | 驗證分數 | 增量 |
|---|---|---|
| 只看棋的內容 | 0.739 | — |
| ＋對手身分通道（開局網路＋段位輪廓） | 0.779 | +0.040 |
| ＋第二個開局網路、中盤樸素貝氏、中盤網路 m1 | 0.806 | +0.027 |
| ＋全局網路 m2、角色輪廓、每折 3 個種子 | 0.815 | +0.009 |
| ＋模型族權重調整（GBM 0.4，兩種集合模型合計 0.6）、多任務集合模型 | 0.816 | +0.001 |
| ＋m1、m2 訓練加長 | 0.824 | +0.008 |
| ＋m2 再訓練三個學習率週期（最後版本） | 0.8267 | +0.003 |

完整的方法說明在 `docs/competition_report.md`（競賽報告的原始檔）。

## 驗證方式

- 8,007 位訓練玩家各只屬於一個段位，所以除了 CNN（以 85% 的玩家訓練一次）之外，所有模型都**按玩家分折**交叉擬合；辨識器另外**按棋局分折**（被辨識的那盤棋不在訓練裡）。
- 模擬題照測試格式建構（同一執色、5／10／15／20 局、讓子 ≤ 1），三個評估合併，按玩家重抽算 95% 區間。
- 每項改動事前寫下採用條件：新舊版本在同一批題目上配對比較，分數增量為正且 log-loss 改善才採用。11/15 以後，公開榜分數只當一致性檢查，不用來選模型或選檔（11/15 以前參考公開榜的情形見競賽報告陸的「驗證上學到的教訓」）。
- 每個候選檔交付前由獨立審查重現。

## 主要模塊的輸入與輸出

依執行順序；第一步的輸入是官方訓練集（`data_raw/v11/`）與測試題（`tests/`），之後每一步讀前面步驟的輸出。每個程式的參數見 `docs/RUNBOOK.md`，完整的執行順序見 `docs/REPRODUCE.md`。

| 步驟 | 程式 | 輸入 | 輸出 |
|---|---|---|---|
| SGF 解析與讓子修正 | `src/parse_sgf.py`（讓子棋以 `src/common.py` 的 `parse_handicap`、`setup_first` 擺上讓子並修正顏色） | 官方訓練集 CSV（`data_raw/v11/training/`）、測試題 CSV（`tests/`） | 壓縮棋譜 `data_proc/v11/games.npz`、手順 |
| 選局與抽取的串接 | `scripts/rebuild_round_a.sh`、`scripts/chain_round_b.sh`、`experiments/chain_round_c.sh`、`experiments/chain_round_d.sh`（選局：`experiments/select_round_c.py`、`experiments/select_round_d.py`） | 壓縮棋譜、每位玩家已分析的局數 | 每位玩家補足到 4、10、15、20、30、40 局的 KataGo 特徵 |
| KataGo 逐手分析 | `src/kata_features.py`（隨機對稱 `katago/analysis.cfg`、固定對稱 `katago/an_fixed.cfg`） | 選出的棋局、KataGo 引擎與兩個網路（`scripts/setup_katago.sh`） | 每手的 policy、勝率、目數與 11 個段位的似然 |
| 每局特徵表 | `src/stack_features.py` | KataGo 逐手輸出 | 每局特徵表 `data_proc/kata_games<輪>.pkl`（本人側 349 個、對手側 70 個特徵） |
| CNN 與每局 logits | `src/train.py`（`scripts/chain_v5.sh` 的設定）、`src/cnn_game_logits.py` | 壓縮棋譜（85% 的訓練玩家）；每局特徵表的棋局 | `runs/v5_policy/best.pt`、每局 10 級 logits `data_proc/cnn_logits_*.npz` |
| 單局 LightGBM | `src/stack_cv.py` | 每局特徵表（`--table`）、CNN logits（`--cnn`）、訓練玩家的段位 | 本人側、對手側的折外與測試後驗（`runs/cv_*`） |
| 開局網路 t2、t5 | `experiments/idnet2.py`（t2）、`experiments/idnet3.py`（t5；模型與評分函式在 `experiments/idnet_lib.py`） | 壓縮棋譜中讓子 ≤ 1 的 963,579 局與 `player_id` | 每折的權重 |
| 中盤局部特徵、樸素貝氏、融合 | `experiments/nbmid_feats.py`、`experiments/idnet_nbfuse.py` | 壓縮棋譜；各辨識器的每折權重 | 融合後的身分後驗 `data_proc/exp/idnet/oid_t25nbm1L2Y.npz` |
| 中盤網路 m1、全局網路 m2 | `experiments/midnet.py`（`midnet_lib.py`）、`experiments/midnet2.py`（`midnet2_lib.py`）；m2 的週期由 `experiments/queues/queue_wr.sh` 執行 | 由壓縮棋譜算出的局部棋盤輸入（`md_p240.npz`、`md_p320.npz`）；m2 的週期另讀前一個週期的權重 | 每折的權重 |
| 對手身分通道 | `experiments/oid_stack.py` | 身分後驗、訓練玩家的段位、單局模型的玩家分折 | 每局本人段位的後驗 |
| 題目特徵與題目模型 | `src/qfeat.py`、`src/fit_agg_gbm.py`（題目 GBM）、`src/qset.py`、`src/qset_mt.py`、`src/fit_qset.py`（集合式與多任務集合式 Transformer） | 單局模型與對手身分通道的折外後驗（`runs/cv_*`、`--chan`） | 題目模型 |
| 測試預測與混合 | `src/predict_stack.py`、`experiments/make_blend_info.py`、`experiments/make_blend_w3.py`、`experiments/precheck_oid.py` | 題目模型、測試棋局的特徵與身分後驗 | 48 個 `submission_*_probs.npz`、`submission_d1qr5.csv` |
| 驗證 harness | `experiments/qset_big.py`、`experiments/oid_cmp.py`、`experiments/diag_1118/r5form_cmp.py` | 折外後驗（由它們抽出的模擬題） | 新舊版本的配對比較 |

**最後版本的入口**：`experiments/chain_r9.sh`（融合辨識器、重建通道與題目模型）→ 最後呼叫 `experiments/chain_mt_build.sh` → `experiments/make_blend_w3.py` 寫出 `submission_d1qr5.csv`；`scripts/verify_final_submission.py` 由 48 個機率檔重組答案並比對。

## 文件

| 檔案 | 內容 |
|---|---|
| `docs/competition_report.md` | 競賽報告的原始檔（依官方大綱：環境、演算方法與模型架構、創新性、資料處理、訓練方式、分析與結論、程式碼、外部資源與參考文獻）；`python -I scripts/build_report_docx.py` 產生官方格式的 Word 檔（需要 pandoc 3.x） |
| `docs/figures/` | 系統架構圖（`make_architecture.py`）與報告第陸章的圖表（`make_report_figures.py`，由保存的驗證結果產生；圖中文字需要 Noto Sans CJK 字型） |
| `docs/REPRODUCE.md` | 重現指南：需求、下載程式與資料、建立環境、只驗證最後一步、從頭重現的順序 |
| `docs/RUNBOOK.md` | 開發期間的操作手冊：資料夾細節、`src/` 程式一覽、每個步驟的指令 |
| `experiments/README.md` | `experiments/` 全部腳本的索引（最後版本用到的列在最前面） |


## Repo 結構

```
README.md                          概觀（本檔）
requirements.txt                   Python 套件與版本
docs/                              競賽報告原始檔、圖表與其產生程式、重現指南、操作手冊
src/                               基礎管線：SGF 解析、KataGo 特徵、CNN、單局與題目模型、測試預測
experiments/                       對手身分通道、harness、各版本的建置鏈與實驗腳本（平的資料夾，索引在 experiments/README.md）
  diag_1111/ … diag_1119/          診斷腳本（都不用測試標籤）
  queues/                          辨識網路的訓練佇列
scripts/                           KataGo 安裝（setup_katago.sh）、最後答案的驗證（verify_final_submission.py）、測試日流程、早期的串接腳本、報告 Word 檔的產生（build_report_docx.py）；另有開發期間的一次性維運腳本（寫死當時的行程編號，不需執行）
katago/*.cfg  licenses/            KataGo 設定檔；KataGo 程式與網路的授權全文
LICENSE                            本 repo 程式碼的授權（MIT）
```

程式執行時會在根目錄建立 `runs/`（各實驗的設定、模型與執行紀錄）、`data_proc/`、`outputs/` 等資料夾。

**不在 repo 內的檔案**（見 `.gitignore`）。其中模型權重、特徵與預測檔（`runs/`、`data_proc/`、`outputs/predictions/`、`submissions/`，約 78 GB）另外備份在 Hugging Face 的私有 repo `penyi/aicup2026-go-artifacts`，還原步驟在該 repo 的 README：

| 位置 | 內容 | 原因 |
|---|---|---|
| `data_raw/`、`data_proc/`、`tests/` | 官方資料與由它導出的特徵 | 資料條款：僅供競賽使用 |
| `submissions/*.csv` | 上傳過的檔案 | 由測試資料導出 |
| `outputs/predictions/` | 各次建置的測試預測與中間檔（約 940 個；11/25 由 repo 根目錄移入，清單在 HF repo 的 `MOVED_FROM_ROOT.txt`） | 同上；建置腳本仍寫到根目錄，重跑後再移入即可 |
| `katago/` 的執行檔與網路、`external/` | 第三方軟體與模型 | `katago/` 的執行檔與網路由 `scripts/setup_katago.sh` 下載；`external/` 是只用於未採用實驗的第三方檔案（humanSL 檢查點與其 Python 程式、SE∞ 權重），沒有下載腳本 |
| `runs/` | 各實驗的設定、模型權重（含單局 LightGBM 模型檔）、大型陣列、執行紀錄 | 由競賽資料訓練、檔案大；可由程式重建 |

## 環境與重現

完整步驟在 `docs/REPRODUCE.md`。安裝：

```bash
git clone https://github.com/joshua12390902/aicup2026-go.git && cd aicup2026-go
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
bash scripts/setup_katago.sh      # KataGo v1.18.2 與兩個網路
```

重點：

- shell 腳本會自己切換到專案根目錄；Python 程式請在專案根目錄執行，直譯器用目前啟用的環境（或以環境變數 `PYTHON` 指定）。
- 環境：Python 3.12 與 `requirements.txt` 的套件（PyTorch 2.14.1 CUDA 12.6、LightGBM 4.7.0 等）；一張 24 GB 以上的 GPU。KataGo v1.18.2 與兩個網路（主網路 `kata1-b18c384nbt`、人類棋風模型 `b18c384nbt-humanv0`）由 `bash scripts/setup_katago.sh` 下載。
- 資料：官方 `AILAB-NDHU/aicup2026-go-dataset` v1.1 解到 `data_raw/v11/`；測試 CSV（由 AI CUP 競賽平台下載）放 `tests/`。
- 只驗證最後一步：由 Hugging Face 私有 repo 下載 48 個題目模型的預測檔與上傳檔（約 5 MB），執行 `python -I scripts/verify_final_submission.py`，800 題全部與上傳檔相同。
- 從頭重現：前處理與 KataGo 特徵 → CNN → 單局模型與基礎題目模型 → 辨識網路 → 建置鏈 `experiments/chain_r6.sh` 到 `chain_r9.sh`；完整指令在 `docs/REPRODUCE.md`，每一步的參數在 `docs/RUNBOOK.md`。主要成本：KataGo 分析約 45 小時，辨識網路約 80–90 GPU 小時，四條建置鏈各約 3.5–4 小時。

## 規則遵循與揭露

- 只用官方訓練集 v1.1（兩項任務共用）與競賽二的測試題；沒有外部棋譜，沒有使用競賽一（玩家辨識）的測試資料（題目檔與候選池）。
- 不以測試資料訓練（無偽標籤、無依測試集統計量調整）；測試棋局除了推論，只用於不改變答案的無標籤檢查（見競賽報告肆的最後一段）。
- 結果全部由程式產生，沒有人工修改或標註。
- 對手辨識只把匿名棋局連到訓練集的匿名 `player_id`，不涉及任何真實身分。
- 外部工具（KataGo 引擎與網路、PyTorch、LightGBM 等）的版本、來源、授權與貢獻列在競賽報告（`docs/competition_report.md`）的捌，KataGo 的授權全文在 `licenses/`。
- 競賽期間 repo 為私有（競賽規則禁止隊伍間共享程式），競賽結束後依報告繳交規定，於 2026-11-27 公開程式碼。

## 授權

本 repo 的程式碼與文件以 MIT 授權釋出（`LICENSE`）。授權範圍不包括：官方競賽資料與由它導出的檔案（依資料條款只能用於本競賽，不在本 repo 內）；KataGo 引擎與網路，依各自的授權（全文在 `licenses/`）；`katago/*.cfg` 改自 KataGo 的設定範例，依 KataGo 的 MIT 授權。
