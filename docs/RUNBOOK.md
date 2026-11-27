# 操作手冊（RUNBOOK）

開發期間的操作手冊：原 `README.md` 的操作內容（2026-11-16 移到這裡；其他文件裡寫的「README §0–§4、§1b、§1c」就是本檔「常用流程」下的同號小節）。各節保留當時的寫法，「目前」「進行中」都指當時。
從下載開始的重現步驟看 `docs/REPRODUCE.md`，專案概觀看 `README.md`；文中引用的每日紀錄（`PLAN.md`）、技術報告（`REPORT.md`）以及 `research/`、`notes/`、`submissions/` 與 `runs/` 下的執行紀錄都是開發紀錄，不在公開 repo 內。

## 管線組成（11/07 的基礎版 `submission_d1q.csv`；之後的版本在其上加對手身分通道，見「常用流程」§1b、§1c）

| 項目 | 內容 |
|---|---|
| 每條管線 | 完整單局 stacker（349 特徵，LightGBM 5 fold）+ 對手通道 stacker（只看對手側 70 個特徵）→ 兩族題目模型：(1) 題目特徵 version 2（`src/qfeat.py`）→ 題目級 LightGBM ×5，兩組 `agg_gbmO`（訓練題大小均勻）、`agg_gbmON`（5/10/15/20）；(2) 題目級集合模型（`src/qset.py`、`src/fit_qset.py`；token = 一局的 56 個數，小型 Transformer + 注意力池化）×5，兩組 `qset`（訓練題局數 1–20）、`qsetN`（5/10/15/20） |
| 混合（`src/blend_subs.py`，等權 16 份） | 題目 GBM 8 份 + 集合模型 8 份 ⇒ 兩族各 0.5。族內：C3 管線（A+B+C 輪，147,979 局）×2（兩次隨機對稱測試抽取各一）+ C1 管線（83,628 局）+ 固定對稱管線（55,706 局）⇒ C3 : C1 : 固定 = 2 : 1 : 1；每組 5 條、各帶兩組題目模型 |
| 模擬：集合模型的增益（`experiments/qset_big.py`，全部 8,007 位玩家、單一條 C3 管線，micro） | 16,014 題：GBM 兩組 0.7409 → 兩族各半 0.7447（+0.0039 [+0.0010, +0.0066]）；評估題只用 HD ≤ 1 的局（測試題型，15,648 題）：0.7416 → 0.7487（+0.0071 [+0.0044, +0.0099]） |
| 模擬：族內權重（3,411 題、兩個題目 seed，micro；`experiments/blend3_cv.py`） | C3 ×2 + C1 + 固定 0.7346 / 0.7346；只用 C3 0.7350 / 0.7283；11/05 的配置（舊隨機 + 舊固定）0.7266 / 0.7198 |
| 公開榜歷程 | 0.7099 → 0.7174 → 0.7147 → 0.7240（對手通道）→ 0.7319（C1）→ 0.7385（C3 + 權重）→ 0.7486（集合模型）；全部紀錄在 `submissions/scores.csv` |

細節看 PLAN 11/05 17:00（對手通道）、11/06 06:55–10:10（C3、權重、第二次測試抽取）、11/06 10:50–13:50（集合模型、大型評估、先驗重查）、11/06 18:10–21:05（單局 MLP、同色題、D1 對 C3；固定偏差的重新量測——20:30 那一條已在 21:05 更正，以 21:05 為準）、11/06 21:35–21:40（D1 候選檔、D1 上的同色題補測）與 `REPORT.md` §3、§4.16–§4.20。11/04 以前的模型與數字（含 11/02 資料遺失前的 `runs/stack_*`、`runs/cv_k8r3f`）只留在 PLAN。

驗證一律用「按玩家分組」的假題目：8,007 位玩家各只屬一個等級，隨機切會嚴重高估。

## 資料夾

```
data_raw/                 官方訓練資料。aicup2026_go_training.tar.xz 解開得 training/train_*.csv（勿改）
  v11/training/           資料集 v1.1（10/31），只多了讓子標記 HD[n]，列順序相同
tests/                    官方測試 CSV 放這裡（11/04 釋出）
data_proc/
  games.npz moves.npy cap_*.npy   parse_sgf.py 產出的壓縮棋譜（每局手順 + 提子事件；v1.0，不含讓子資訊）
  v11/                    同上但由 v1.1 解析：games.npz 多 hd 欄位，讓子局已擺讓子、顏色正確。設 AICUP_PROC=data_proc/v11 使用
  hd.npy                  每局讓子數（int8，與 games.npz 同順序）
  split.npz               make_split.py：驗證玩家 15%、3,697 道 5–20 局假題目
  kata/                   KataGo 第 1 輪：每人 4 局（31,991 局），主網路 + rank_8k/1d/5d
  kata2/                  KataGo 第 2 輪：同一批局，人類模型 rank_15k/4k/2k/3d/7d（11/01 補跑中）
  kata3/                  KataGo 第 3 輪：每人另 2 局（13,900 局），主網路 + 全部 8 個 profile
  kata_hdfix/             第 1–3 輪裡的讓子局（HD≥2）用正確棋盤重抽（主網路 + 8 profile）；stack_features.py --fix-dirs 覆蓋
  kata_val8/              驗證玩家各再抽 8 局，用來組 5–20 局的真實規模驗證題
  kata_games8.pkl / kata_games3.pkl   8 profile 的每局特徵表（第 1+2 輪／第 3 輪）
  kata_games.pkl          stack_features.py 產出的每局特徵表
  cnn_logits_v4.npz       cnn_game_logits.py 產出的每局 CNN logits（stacker 用）
  fake_test/              官方格式的假測試檔（10 題，每級 1 題）＋ truth.csv，用來乾跑測試流程
katago/
  bin/squashfs-root/usr/bin/katago   已解開的 KataGo v1.18.2（CUDA 版）
  kata1-b18c384nbt.bin.gz            主網路
  b18c384nbt-humanv0.bin.gz          人類風格模型（可指定段位 profile）
  analysis.cfg                       analysis engine 設定（maxVisits=1、64 執行緒）
runs/<name>/              每個實驗的 log、history.csv、best.pt；stack_<name>/ 為 LightGBM 模型與 meta.json
scripts/                  setup_katago.sh（下載並解開 KataGo）、chain_pass3.sh（等第 2 輪結束自動接第 3 輪）
outputs/predictions/      （不進 git）各次建置的測試預測與中間檔。建置與審查腳本都在 repo 根目錄讀寫 submission_*.csv／*_probs.npz；
                          11/25 建模結束後把根目錄的 943 個檔移到這裡（清單 MOVED_FROM_ROOT.txt）。要重跑某支讀舊檔的腳本，先把需要的檔移回根目錄
```

## 環境

- 從下載程式碼與資料開始的重現步驟在 `docs/REPRODUCE.md`。shell 腳本會自己切換到 repo 根目錄；Python 程式與下面的指令都在 repo 根目錄執行，直譯器用目前啟用的環境（或以環境變數 `PYTHON` 指定）。
- `kata_features.py` 從執行中 Python 環境的 `lib/python*/site-packages/nvidia/` 找 cuDNN、cuBLAS 給 KataGo 用，所以環境要裝 torch cu12x。
- KataGo 官方的 Linux 檔是 AppImage，需要 FUSE；`scripts/setup_katago.sh` 用 `--appimage-extract` 解開，程式直接呼叫 `katago/bin/squashfs-root/usr/bin/katago`。
- GPU：CNN 訓練約 8–13 GB，KataGo 抽取最多約 20 GB。長任務用 `setsid nohup ... &` 啟動，斷線不會被殺。

## 程式一覽（`src/`）

| 檔案 | 用途 |
|---|---|
| `common.py` | SGF 解析、提子重播、特徵平面（14 / 15 / 21 層）、官方指標 `score_metric`、配合評分的決策 `decide` |
| `parse_sgf.py` | 10 個訓練 CSV → `data_proc/` 壓縮陣列（42 秒） |
| `make_split.py` | 按玩家分組切 train/val，產生假題目 |
| `data.py` | 讀壓縮資料、MIL 包取樣器（等級均勻 → 玩家 → 數局 × 數手）、8 對稱增強 |
| `model.py` | SE-ResNet `RankNet`，逐手輸出 10 級 logits |
| `train.py` | CNN 訓練，包內 logits 平均算 loss；`--use-opp` 加對手的手、`--libs` 加氣數平面、`--ema`、`--policy-w`（輔助下一手 policy head）、`--bt-w`（Bradley–Terry 棋力頭，v7 用過，無效） |
| `eval_full.py` | 在全部假題目上完整驗證，印混淆矩陣與分局數分數；`--save` 存機率給校正用 |
| `calibrate.py` | 擬合溫度 + 類別偏置，回報 2-fold 交叉驗證分數，存 `*.calib.npy` |
| `predict.py` | 只用 CNN 產生提交檔 |
| `kata_features.py` | 呼叫 KataGo analysis engine，抽每手的主網路 policy、勝率、各段位人類似然 |
| `stack_features.py` | 把逐手 KataGo 特徵彙整成每局一列；可合併多輪抽取 |
| `cnn_game_logits.py` | 用 CNN 算每局平均 logits，當 stacker 特徵；`--cap 0` 用全部手（C/D 輪的 `cnn_logits_v5all_*.npz`）；`--by-side` 另存只看目標方／只看對手方著手的平均 logits（目前沒有模型使用） |
| `stack.py` | LightGBM 每局分類，同玩家各局聚合後用官方指標評估 |
| `predict_stack.py` | **測試當天用**：測試 CSV → KataGo → CNN → LightGBM → 題目聚合 → 提交檔與 `*_probs.npz`。`--stack` 可給同一組的多條管線（各自預測後機率平均）；`--agg gbm_pool --agg-prefix <prefix>` 選題目模型（`fit_agg_gbm.py --out-prefix`）；`<stacker>/<prefix>_meta.json` 存在時自動帶入對手通道 stacker 與彙總特徵。`--agg qset --agg-prefix qset\|qsetN` 改用題目級集合模型（`fit_qset.py` 的輸出；`--agg-prefix` 的預設值 `agg_gbm` 是 GBM 的前綴，集合模型一定要自己給）。`--stack` 給的目錄也可以是 `stack_nn.py` 寫出的單局 MLP 目錄或混合目錄（`meta.json` 的 `kind` 是 `nn` / `mix`）；這條路沒有用在任何提交 |
| `qfeat.py` | 題目特徵，`fit_agg_gbm.py`（訓練題）與 `predict_stack.py`（測試題）共用。version 1 = 完整 stacker 的證據 + 雙方 humanSL 加總；version 2 再加對手通道證據與彙總特徵（勝率、雙方 humanSL 估計與差距、手數、執色、讓子等） |
| `fit_agg_gbm.py` | 題目層級 LightGBM（第二層，`predict_stack.py --agg gbm_pool` 用），預設 5 個 seed。新旗標：`--chan <對手通道 stacker>`（題目特徵加入對手通道證據）、`--extras`（加入 `qfeat.py` 的彙總特徵）、`--nset 5,10,15,20`（訓練題大小只抽這幾種，預設是 1..n 均勻）、`--out-prefix`（題目模型檔名前綴，預設 `agg_gbm`）、`--no-check`（跳過 fold-crossed 檢查）、`--max-hd 1`（訓練題只從 HD ≤ 1 的局抽；11/06 量過沒有增益，不使用）、`--same-colour`（每道訓練題只用同一執色的局——每題隨機選一色，比照測試題，建議與 `--max-hd 1` 併用；**預設關閉**，11/06 用大型評估量過沒有分數增益，不採用） |
| `qset.py` | 題目級集合模型（token = 一局）：每局 56 個數的 token（完整 stacker 的證據、對手通道 stacker 的證據、雙方 humanSL 曲線、14 個單局純量）→ 小型 Transformer（d 96、2 層、無位置編碼）+ 注意力池化 → 10 級。`fit_qset.py`（訓練題）與 `predict_stack.py --agg qset`（測試題）共用同一份 token 程式 |
| `qset_mt.py` | 多任務集合模型（最後版本的第三個題目模型族）：與 `qset.py` 相同的 token，主幹為 Transformer 加門控注意力池化，三個頭（10 級分類、玩家層級的對比學習嵌入、帶不確定度的段位迴歸）；輸出 0.7 × 分類機率 + 0.3 × 高斯段位分布。由 `fit_qset.py --mt` 訓練、`predict_stack.py --agg qset` 使用 |
| `fit_qset.py` | 訓練一條管線的集合模型：`fit_qset.py <cv> --table … --chan <對手通道 stacker 目錄> [--seeds 5] [--seed k] [--nset 5,10,15,20] [--out-prefix qset\|qsetN] [--crossval]`。訓練題從 stacker 的 OOF 單局輸出即時抽，每個 seed 另留 15% 玩家做 early stopping；寫出 `<cv>/<prefix>_s*.pt` 與 `<cv>/<prefix>_meta.json`。`--crossval` 不存模型，改印按玩家折交叉擬合的模擬題分數。`--same-colour`（訓練題同一執色，與 `fit_agg_gbm.py` 的同名旗標相同）**預設關閉**，11/06 量過不採用。用法見「常用流程」第 1 節 |
| `nnstack.py` | 單局 MLP 的共用模組（第一層的第二個模型家族，11/06 試過，**不在採用的管線內**）：自己寫的分位數 → 常態轉換（`qt_fit` / `qt_apply`，不用 sklearn 的 QuantileTransformer）、MLP `Net`、`predict_dir`（測試端：一個 `stack_nn.py` 目錄內所有 fold × seed 模型的機率平均）。`stack_nn.py`（訓練）與 `predict_stack.py`（測試）共用同一份程式，只存陣列與 state dict |
| `stack_nn.py` | 在既有 LightGBM stacker（`stack_cv.py` 的目錄）的特徵、棋局與玩家折上訓練單局 MLP，輸出按玩家的 OOF：`python src/stack_nn.py runs/cv_ABC3d0_v5 [--out runs/cv_ABC3n0_v5] [--mix runs/cv_ABC3m0_v5] [--seeds 3] [--seed-start k]`。`<out>`（預設 `<cv>_nn`）：`nn_f{f}_s{s}.pt`、`nn_qt_f{f}.npy`、`oof.npz`、`meta.json`（`kind: nn`）；`--mix <dir>` 另寫 stacker 與 MLP 單局機率平均的目錄（`oof.npz`、`meta.json` 的 `kind: mix`；`--mix-weight` 是 MLP 的權重，預設 0.5），`fit_agg_gbm.py`、`fit_qset.py`、`predict_stack.py` 把它當一般的 stacker 目錄讀。預設 512×3、dropout 0.3、每折 3 seed、內層 12% 玩家早停，一條管線約 2 分鐘。**不在採用的管線內**：C3 管線 0 上單局 OOF acc 0.3938 → 0.4013、logloss 1.5001 → 1.4825，但正式形式（題目 GBM + 集合模型各半）的題目分數不變（+0.0003～+0.0007，CI 含 0；PLAN 11/06 18:10、`REPORT.md` §4.20(b)）；程式保留，若最後做總重建再考慮 |
| `blend_subs.py` | 把數次 `predict_stack.py` 的題目機率（`*_probs.npz`）平均（預設等權；`--weights w1 w2 …` 每個檔一個權重，會自動正規化），寫出提交檔與除掉 natural 先驗的 `<out>_uniform.csv`；`--alpha a` 另寫 `<out>_a<a>.csv`（後驗除以 natural^a；0 = natural、1 = uniform，0.5 是 11/06 的折衷候選） |
| `hd_detect.py` / `dup_check.py` | 無 HD 標記時的讓子偵測器（`--train` 擬合）；測試局對訓練集的手順雜湊比對。11/06 把偵測器跑在全部 10,000 局測試棋譜上當檢查：只有 4 局被判為讓子（HD[0] 3 局、HD[1] 1 局）⇒ 測試集確實沒有讓 2 子以上的局（預測要整批呼叫，不要逐局呼叫 LightGBM predict） |
| `make_fake_test.py` | 從驗證玩家做官方格式的假測試檔（每級 2 題）與 truth.csv；`--score` 評分提交檔 |
| `stack_cv.py` / `agg_compare.py` / `agg_q2.py` | 5-fold OOF stacker（meta 含 T(n)、lr、lr_pool）；題目層級聚合規則比較（agg_q2 含 lr_pool）。`stack_cv.py` 新旗標：`--seed-start k`（同一組管線的第 k 條；fold 不變）、`--feat-keep <regex>`（只留符合的特徵欄：對手通道 stacker 用 `'^(o_\|n_moves$\|color$\|hd)'`）、`--feat-drop <regex>`（丟掉符合的欄：C/D 表對齊成 349 個特徵） |
| `seq_data.py` | 把已分析棋局的 KataGo 逐手輸出做成 token 序列（每手一個 token，雙方都有；56 維）給 `seq_train.py`；輸出 `data_proc/seq/*.npz` |
| `seq_train.py` | KataGo 逐手輸出的序列 Transformer：[CLS \| 目標方 token 平均 \| 對手 token 平均] → 每局 10 級 logits；按 stacker 的 fold 交叉訓練，輸出是 OOF。`--bag K`（同玩家多局 bag 訓練）、`--side-only opp\|target`（只餵一方的著手）、`--preset all\|main\|mainN`（token 特徵子集）。**只能用固定對稱抽取的 token**（`data_proc/seq/F.npz`；隨機對稱的 token 會洩漏等級，PLAN 11/05 16:25）。實驗用，沒有測試端，未進提交 |
| `mseq_data.py` | 原始手順 token（不用引擎，全部 100 萬局）：numba 重播棋盤，每手的落點、3×3 棋形與 20 個盤面特徵，給 `mseq_train.py`；輸出 `data_proc/mseq/` |
| `mseq_train.py` | 原始手順的對局序列 Transformer，同玩家 1..K 局 bag 訓練，在驗證玩家上以測試題型（5/10/15/20 局、同一執色）評分；`--pool all\|opp\|target`。實驗用（約等於 CNN 水準），未進提交 |
| `hsl.py` / `hsl_data.py` / `hsl_train.py` / `hsl_game_logits.py` | KataGo humanSL PyTorch 檢查點的載入（白名單 unpickler）、KataGo 格式輸入、等級微調、每局輸出。實驗用（PLAN 11/04 16:25–11/05 00:10），未進提交 |

## 讓子棋（dataset v1.1）

HD≥2 的局，SGF 沒有擺讓子而且手順顏色反轉（第一個 ;B[..] 其實是白棋），HD1 是讓先（無貼目）。`common.py` 的
`parse_handicap / setup_first` 處理這件事，所有平面、重放、`target_move_indices(n, color, first)` 都多了 `setup, first` 參數，預設值等於舊行為。
`kata_features.py` 對 HD≥2 送 `initialStones` + `initialPlayer=W` + komi 0.5；`stack_features.py` 多 `hd, hd1, hd2p, hd_signed` 特徵。
**測試日先確認測試 SGF 有 HD 標記**（`grep -c 'HD\[' tests/rank_prediction_test_*.csv`）；沒有的話要另外偵測（讓子局前 20 手不會落在星位）。
CSV 的 `color` 欄是**實際**執色（不是 SGF 反轉後的標記），11/02 用逐手 humanSL 驗證：HD≥2 的 2,639 局中，依此取出的目標方估計與標籤的 Spearman 相關 0.77，另一方只有 0.32；實際黑方在 87% 的局被估為較弱的一方。
KataGo 查詢目前用 chinese 規則、HD0/HD1 貼 7.5、HD≥2 貼 0.5；官方 Q&A 說實際是日本規則 6.5 目、HD1 無貼目。訓練與測試的設定一致，差異只影響勝率類特徵的絕對值（損失類特徵是相減值，幾乎不受影響）。若要改成 6.5/0.5 要全部重抽，不在 11/04 前做。

## 評估：micro 與 macro

驗證題目數 ∝ 每級玩家數（A 最多、1D 最少），stacker 的訓練列也是；若測試每級題數均勻，要看每級平均（macro）分數。
`stack.py --balance` 用類別平衡權重訓練，`calibrate.py --balanced` 以 macro 為目標校正，`predict_stack.py --prior-correct` 對未平衡的 stacker 除以訓練先驗。
`eval_full.py` 同時印 micro 與 macro。

## 常用流程

### 0. 測試日檢查清單（11/04）

整份清單可一次跑完：`bash scripts/test_day.sh [--fake] [STACK] [CKPT] > runs/test_day.out`（第 1、2、3、5、7 項 + natural / uniform 兩個提交檔；`--fake` 用假測試檔乾跑並評分；`SKIP_KATA=1` 沿用已抽的特徵）。
接著 `bash scripts/test_day_fixed.sh [--fake] > runs/test_day_fixed.out`：多抽一輪固定對稱，寫出 `submission_fixed.csv` 與兩者平均的 `submission_blend.csv`、`submission_blend_uniform.csv`。
11/04 05:37 兩支都用 `--fake` 乾跑通過（`runs/dry_p5.out`、`runs/dry_f5.out`）。

1. `grep -c 'HD\[' tests/rank_prediction_test_*.csv`：測試 SGF 是否帶讓子標記。沒有的話，設 `AICUP_DETECT_HD=1` 再跑 predict_stack：`parse_handicap` 會改用 `src/hd_detect.py` 的 LightGBM 偵測器（星位是否整局未落子、各星位附近第一手的位置與顏色；用 100 萬局的 HD 標記訓練，`runs/hd_detect.out` 有 holdout 混淆矩陣）。
2. 看 `num_games` 分布與題數；題目每級是否均勻無法得知，目前假設均勻（用 `--balance` 的 stacker 或 `--prior-correct`）。
3. 暫停 CNN 訓練（`pkill -STOP -f '[s]rc/train.py --name v6_policy'`，跑完用 `-CONT` 接回），讓 KataGo 獨佔 GPU。現在是單一 pass 11 profile（主網路 + 11 個 humanSL 一次抽完）：
   獨佔約 7,265 局/小時（64 threads，batch 64），8,000 局約 1.1 小時，固定對稱再一輪同樣時間；與訓練共用約減半。
4. 先用假測試檔乾跑一次確認環境（`data_proc/fake_test/`），再跑正式測試。
5. `python src/dup_check.py --tests tests/rank_prediction_test_*.csv`（不可用 `tests/*.csv`，`tests/` 裡還有說明檔與範例檔）：測試 SGF 的手順雜湊對訓練集比對（2 秒），列出命中的題目、訓練等級、玩家與執色到 `data_proc/test_dups.csv`。11/04 實測 0 局重複。訓練集內部 100 萬局手順全部唯一（11/02 驗證），所以只需比對測試對訓練；假測試檔 229 局全部命中、執色一致（自我驗證）。玩家辨識子題的候選庫不使用（PLAN 11/05 15:10：未下載、未檢查）；原本比對候選庫的 `--pools` 選項從未執行，11/25 已從程式刪除。
6. 記下測試題的 `num_games` 分布，之後 `agg_compare.py --nmin/--nmax` 和 LR 的模擬題照這個分布抽。
7. 跑完 `predict_stack.py` 後做對抗驗證：`python src/adv_val.py --train data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl --test data_proc/test_feats/test_table.pkl`。
   AUC 接近 0.5 才正常（同表隨機對半 0.503，不同抽取輪次之間 0.528）；明顯高於 0.6 代表解析或 KataGo 設定前後不一致，先找原因再提交。
8. 提交策略：**排名看最後一次上傳**，額度 5 次（計算方式的觀察不一致：11/06 像滾動 24 小時、11/07 像日曆日；以網站顯示的剩餘次數為準，不要自己推算）。公開榜每題分數標準差約 0.38，若公開榜只有幾百題，標準誤約 0.02，小於這個的差距相信 CV。最終版提前一天上傳，之後不再傳實驗版。

### 1. 基礎流程的提交檔（11/06–11/07 的版本）

本節保留 11/06 當時的寫法，「目前」「進行中」都指當時。最後的版本在這個基礎流程上加了對手身分通道，見 §1b、§1c 與其後的「目前版本」段。

目前的最終檔 `submission_qs.csv` 由下列步驟產生（(a)–(e) 產生題目 GBM 一族的 `submission_c3x.csv`，(f) 加上集合模型）。每一步是一支串接腳本：已有輸出的步驟會自動跳過，可重跑接續。輸出導到 `runs/*.out`；後一支腳本靠前一支輸出檔裡的 `*_DONE` 字樣等待，所以 `runs/chain_round_c.out`、`runs/chain_test2.out`、`runs/chain_round_d.out`、`runs/chain_qset_sub.out`、`runs/chain_dx_D1.out`（`chain_dx_qset.sh` 等後兩個）這幾個檔名不能改。

```
# 在 repo 根目錄執行
# (a) 測試局的 KataGo 特徵：隨機對稱第一次 → data_proc/test_feats；固定對稱 → data_proc/test_featsF（11/04 已跑）
bash scripts/test_day.sh > runs/test_day.out 2>&1
bash scripts/test_day_fixed.sh > runs/test_day_fixed.out 2>&1

# (b) A+B 的 10 條管線補上對手通道 stacker（cv_ABo{0..4}、cv_ABfo{0..4}）與兩組題目模型，並用假測試乾跑一次
#     → submission_agg_gbm{O,ON}{R,F}_probs.npz、submission_opp.csv
bash experiments/chain_opp_sub.sh > runs/chain_opp_sub.out 2>&1

# (c) KataGo C 輪：每人補到 10 / 15 / 20 局（局的清單 data_proc/exp/keysC{1,2,3}.pkl 由 experiments/select_round_c.py 產生）
bash experiments/chain_round_c.sh > runs/chain_round_c.out 2>&1
#     該階段完成後重建管線：cv_AB<TAG>d{0..4}_v5 + cv_AB<TAG>o{0..4} → submission_agg_gbm{O,ON}<TAG>_probs.npz、submission_<tag>.csv
bash experiments/chain_cx_sub.sh C1 > runs/chain_c1_sub.out 2>&1
bash experiments/chain_cx_sub.sh C3 > runs/chain_c3_sub.out 2>&1

# (d) 測試局第二次隨機對稱抽取（data_proc/test_feats2，94.8 分）+ C3 管線預測 → submission_agg_gbm{O,ON}C3b_probs.npz
bash experiments/chain_test2.sh > runs/chain_test2.out 2>&1

# (e) 題目 GBM 一族的混合（11/06 上午的檔）：C3（第一次抽取）+ C3（第二次抽取）+ C1 + 固定對稱，等權 8 份 ⇒ C3 : C1 : 固定 = 2 : 1 : 1
python -I src/blend_subs.py \
  --probs submission_agg_gbmOC3_probs.npz  submission_agg_gbmONC3_probs.npz \
          submission_agg_gbmOC3b_probs.npz submission_agg_gbmONC3b_probs.npz \
          submission_agg_gbmOC1_probs.npz  submission_agg_gbmONC1_probs.npz \
          submission_agg_gbmOF_probs.npz   submission_agg_gbmONF_probs.npz \
  --tests $(ls tests/rank_prediction_test_*.csv) --stack runs/cv_AB_v5 --out submission_c3x.csv
python -I experiments/diff_subs.py submission_c1.csv submission_c3x.csv   # 與另一份提交檔差幾題

# (f) 題目級集合模型（11/06 已跑，11:25–13:41，與 KataGo D1 共用 GPU）：15 條管線（C3、C1、固定各 5 條）各訓練兩組（qset、qsetN）
#     → 測試預測 submission_qset{,N}{C3,C3b,C1,F}_probs.npz（8 份）→ 與 (e) 的 8 份 GBM 檔加權混合 → submission_qs.csv
#     參數：[W=0.5]（集合模型一族的權重；GBM 每檔 (1−W)/8、集合模型每檔 W/8）[out=submission_qs.csv]
bash experiments/chain_qset_sub.sh > runs/chain_qset_sub.out 2>&1

# (g) 同一組 16 份另寫折衷先驗版：--alpha 0.5 → submission_qs_a0.5.csv（W = 0.5 時 16 份等權，不必給 --weights；
#     submission_qs.csv 與 submission_qs_uniform.csv 也會重寫，內容不變）
python -I src/blend_subs.py \
  --probs submission_agg_gbmOC3_probs.npz  submission_agg_gbmONC3_probs.npz \
          submission_agg_gbmOC3b_probs.npz submission_agg_gbmONC3b_probs.npz \
          submission_agg_gbmOC1_probs.npz  submission_agg_gbmONC1_probs.npz \
          submission_agg_gbmOF_probs.npz   submission_agg_gbmONF_probs.npz \
          submission_qsetC3_probs.npz      submission_qsetNC3_probs.npz \
          submission_qsetC3b_probs.npz     submission_qsetNC3b_probs.npz \
          submission_qsetC1_probs.npz      submission_qsetNC1_probs.npz \
          submission_qsetF_probs.npz       submission_qsetNF_probs.npz \
  --tests $(ls tests/rank_prediction_test_*.csv) --stack runs/cv_AB_v5 --alpha 0.5 --out submission_qs.csv
```

- 檔名代號：`O` / `ON` = 題目模型 `agg_gbmO` / `agg_gbmON`；`R` = A+B 隨機對稱 5 條、`F` = 固定對稱 5 條、`C1` / `C3` = 該階段資料訓練的 5 條、`C3b` = C3 管線在第二次測試抽取上的預測。A+B 隨機對稱的 `OR`、`ONR` 11/06 起不進最終混合（PLAN 11/06 07:20）。集合模型的檔名是 `submission_qset<組>_probs.npz`（`qset`）與 `submission_qsetN<組>_probs.npz`（`qsetN`），組代號相同。
- `blend_subs.py`：`--probs` 的每個檔等權平均（不給 `--weights` 時）；`--weights w1 w2 …` 每個檔一個權重，順序與 `--probs` 相同，會自動正規化；`--alpha a` 另寫 `<out>_a<a>.csv`（後驗除以 natural^a 再決策；0 = natural、1 = uniform）；`--stack` 只用來讀 natural 先驗、另寫 `<out>_uniform.csv`；`--tests` 的順序決定輸出列的順序（private 在前，與已計分的檔相同）。(e) 裡把兩個 `C3b` 檔換成再列一次 `OC3`、`ONC3`，就是 `submission_c3w.csv`。11/06 以這些指令重算核對過：(e) 的兩組檔案得到的 800 題答案與 `submission_c3x.csv`、`submission_c3w.csv` 完全相同；(g) 寫出的兩個檔與現有的 `submission_qs.csv`（＝已上傳的檔）、`submission_qs_a0.5.csv` 逐位元組相同。
- 先驗：已上傳的 `submission_qs.csv` 是 natural。`submission_qs_a0.5.csv`（α = 0.5）只是候選，是否上傳、最後留哪一份尚未決定（PLAN 11/06 13:15–13:50）。
- `chain_cx_sub.sh` 也接受 `C2`（A+B+C1+C2）；實際只跑了 C1 與 C3。
- 測試 SGF 沒有 HD 標記時，各腳本會自動設 `AICUP_DETECT_HD=1`。
- 固定與隨機對稱的特徵不能混用：`cv_ABf*_v5`、`cv_ABfo*` 只配 `data_proc/test_featsF`，其餘管線配 `data_proc/test_feats` 或 `data_proc/test_feats2`。
- KataGo 抽取期間不要再加 GPU 工作：11/05 與 Transformer 訓練、LightGBM 共用時從 7,000 掉到約 3,100 局/小時。
- CPU 只有 14 核，重建期間所有工作都卡在 CPU。LightGBM 的單列預測要批次化並限制執行緒：11/06 18:17 讓子偵測逐局呼叫 predict，佔滿 14 核約 10 分鐘、拖慢了 D1 的 CNN 步驟，改成批次預測後 3 秒跑完。
- **renice 在當時的環境裡是單向的**：沒有 `CAP_SYS_NICE`，nice 值只能調高、不能調回（`renice -n 0` 回 Permission denied）。`experiments/nice_d2.sh` 的「恢復優先權」因此沒有生效（腳本把錯誤訊息丟掉了還印出 RESTORED），D2 的 KataGo 會維持 nice 15 到跑完。renice 只對「之後不需要恢復」的工作用；要低優先權就在啟動時用 `nice`（PLAN 11/06 21:35）。

**D 輪（11/06 進行中）**：下面四支已在 tmux session `aicup` 的 `roundD`、`dxD1`、`dxD2`、`dqD1` 視窗執行，不要重複啟動；機器重啟後才需要重跑（都能接續）。11/06 21:35 的進度：D1 已全部完成——KataGo 18:01 完成（57,696 局，555 分鐘），`ROUND_D1_DONE` 18:32，`chain_dx_sub.sh D1` 18:35–21:27，`chain_dx_qset.sh D1` 21:31 完成，`submission_d1q.csv`、`submission_d1q_uniform.csv`、`submission_d1q_a0.5.csv` 已產出並通過格式檢查（尚未上傳）。D2 的 KataGo 以低優先權進行中（8,192 / 49,196 局、180 分鐘，預計 11/07 上午完成）；`dxD2` 等它的 `ROUND_D2_DONE`。D1 對 C3 的配對評估沒有分數增益（+0.0002 [−0.0023, +0.0027]），所以 **D2 之後不再抽 KataGo**；D 輪管線仍照下面的預設權重併入（PLAN 11/06 20:30、21:35）。

```
bash experiments/chain_round_d.sh > runs/chain_round_d.out 2>&1    # 等 runs/chain_test2.out 的 TEST2_DONE；D1 每人補到 30 局（57,696 局）→ D2 每人 40 局（49,196 局）
bash experiments/chain_dx_sub.sh D1 > runs/chain_dx_D1.out 2>&1    # 等 ROUND_D1_DONE → cv_ABD1d{0..4}_v5 + cv_ABD1o{0..4} → submission_d1.csv（只有題目 GBM）
bash experiments/chain_dx_sub.sh D2 > runs/chain_dx_D2.out 2>&1    # 等 ROUND_D2_DONE → submission_d2.csv
bash experiments/chain_dx_qset.sh D1 > runs/chain_dx_qset_D1.out 2>&1   # 等 runs/chain_dx_D1.out 的 D1SUB_DONE 與 runs/chain_qset_sub.out 的 QSET_SUB_DONE
                                                                        # → D1 管線的集合模型（qset、qsetN）→ submission_d1q.csv（GBM + 集合模型，natural）

# 輔助腳本（可選；D1 三支都用過）：與上面的主流程平行先做，命令與主流程逐字相同；主流程遇到已存在的檔案會跳過。
# 目的是不讓集合模型排在題目 GBM 之後：D1 的 submission_d1q.csv 從原本估的 22:00–22:30 提前到 21:31
bash experiments/help_dx_stack.sh D1 "4 3"   # 等 ROUND_D1_DONE → 第 4、3 條的完整 stacker 與對手通道 stacker（印 HELP_STACKERS_DONE）
                                             # → 等 runs/chain_dx_D1.out 的 CV_DONE → 這幾條的題目 GBM agg_gbmO、agg_gbmON（印 HELP_QMODELS_DONE）；11/06 18:35 用過
bash experiments/help_dx_qset.sh D1 "4 3"    # 指定管線（這裡是第 4、3 條）的兩組集合模型（qset、qsetN），stacker 一好就訓練；要在 D1SUB_DONE 之前啟動，
                                             # 11/06 的 D1 同時開了三個實例："0 1"、"4 3"、"2"（十個集合模型 20 分鐘做完）。
                                             # 一個 GPU 空位一個實例、各實例的管線清單不要重疊；主流程看到 qset_meta.json / qsetN_meta.json 就跳過。
                                             # 11/06 20:24–20:44 十個集合模型全部完成，每個約 7 分鐘
bash experiments/help_dx_qsetpred.sh D1      # 等 5 條管線的 qset_meta.json / qsetN_meta.json 都在 → 集合模型的測試預測倒序先跑（qsetN、qset × 兩次測試抽取，
                                             # 第二次抽取先做）→ submission_qset{,N}D1{,b}_probs.npz（印 HELP_QSETPRED_DONE）；主流程順著做，已有的檔跳過。11/06 20:51–21:24
bash experiments/nice_d2.sh                  # 機器只有 14 核、工作都卡在 CPU：D1 重建期間把 D2 的 KataGo 降到 nice 15（參數：[標記] [檔案] [keys 檔名樣式]）。
                                             # 注意：腳本最後的「恢復優先權」在當時的環境裡不會生效（沒有 CAP_SYS_NICE，nice 只能調高不能調回，
                                             # 卻仍印出 RESTORED）；D2 的 KataGo 會維持 nice 15 到跑完。只對之後不需要恢復的工作用
bash experiments/run_qbig_dx.sh D1 0 > runs/qbig_D1.out 2>&1   # 評估用：D1 第 0 條管線的 stacker 一出來就跑大型評估，並與 C3 配對（見下面「題目層級的評估」）
```

`chain_dx_sub.sh` 先印新管線與 C3 管線的配對比較（`experiments/c1_cv.py`），再在兩次隨機對稱測試抽取上各預測一份，預設混合 10 份：D 的 4 份（`O<TAG>`、`ON<TAG>`、`O<TAG>b`、`ON<TAG>b`）+ `OC3`、`ONC3b` + `OC1`、`ONC1` + `OF`、`ONF` ⇒ D : C3 : C1 : 固定 = 2 : 1 : 1 : 1，最後印出與 `submission_c3x.csv` 差幾題。

`chain_dx_qset.sh <D1|D2> [W=0.5] ["2 1 1 1"]`：替 D 輪的 5 條管線訓練兩組集合模型，在兩次測試抽取上預測（`submission_qset{,N}<TAG>{,b}_probs.npz`），再把 24 份混合成 `submission_<tag>q.csv`——兩族（題目 GBM × (1 − W)、集合模型 × W）各 12 份：D 4 份、C3 4 份、C1 2 份、固定 2 份，組權重 D : C3 : C1 : 固定 預設 2 : 1 : 1 : 1，組內等權（**D2 時多一組 D1**，沿用 D1 那次的 8 個機率檔：共 32 份，組權重 D2 : D1 : C3 : C1 : 固定 預設 2 : 1 : 1 : 1 : 1，輸出 `submission_d2q.csv`；11/06 21:50 修改，D1 的參數與產出 `submission_d1q.csv` 時逐字相同）；最後印出與 `submission_c3x.csv`、`submission_qs.csv` 各差幾題。它只寫 natural 版（與 `_uniform.csv`）。D1 的折衷先驗版要另外跑：11/06 21:35 已加 `--alpha 0.5` 重跑混合，產出 `submission_d1q_a0.5.csv`，重跑後 `submission_d1q.csv` 與 `submission_d1q_uniform.csv` 的 md5 不變。下面是依腳本的預設權重寫成的指令：

```
G=""; Q=""; for n in D1 D1b C3 C3b C1 F; do
  G="$G submission_agg_gbmO${n}_probs.npz submission_agg_gbmON${n}_probs.npz"; Q="$Q submission_qset${n}_probs.npz submission_qsetN${n}_probs.npz"; done
W="2 2 2 2 1 1 1 1 2 2 2 2"   # 每檔的相對權重：D 4 份、C3 4 份、C1 2 份、固定 2 份 ⇒ 組權重 2 : 1 : 1 : 1（blend_subs.py 會正規化）
python -I src/blend_subs.py --probs $G $Q --weights $W $W \
  --tests $(ls tests/rank_prediction_test_*.csv) --stack runs/cv_AB_v5 --alpha 0.5 --out submission_d1q.csv   # 另寫 submission_d1q_a0.5.csv
```

**腳本內每條管線的指令**（`experiments/chain_cx_sub.sh`；集合模型的兩段在 `experiments/chain_qset_sub.sh`、`experiments/chain_dx_qset.sh`；都以 `AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -I` 執行，下面簡寫成 `python`。`$TB` = `data_proc/kata_gamesA.pkl`、`kata_gamesB_val.pkl`、`kata_gamesB_tr.pkl` 加上到該階段為止的 `kata_gamesC*.pkl`；`$CN` = 對應的 `data_proc/cnn_logits_v5all_*.npz`；`$k` = 0..4）：

```
# 完整 stacker：C 表比 A/B 表多的欄位用 --feat-drop 丟掉，對齊成 A/B 管線的 349 個特徵
python src/stack_cv.py --name AB${TAG}d${k}_v5 --table $TB --cnn $CN --threads 6 --seed-start $k \
  --feat-drop '^(x_|y_|xopen_|xmid_|xend_|yopen_|ymid_|yend_|d_mle$|e_)'
# 對手通道 stacker：只留對手側特徵與讓子、執色、手數（70 個），不給 --cnn；seed 與 fold 和所屬管線相同
python src/stack_cv.py --name AB${TAG}o${k} --table $TB --threads 6 --seed-start $k --feat-keep '^(o_|n_moves$|color$|hd)'
# 兩組題目模型，各 5 個 LightGBM：runs/cv_AB${TAG}d${k}_v5/agg_gbmO_s*.txt、agg_gbmON_s*.txt 與 <prefix>_meta.json
python src/fit_agg_gbm.py runs/cv_AB${TAG}d${k}_v5 --table $TB --seed $k --no-check --chan runs/cv_AB${TAG}o${k} --extras --out-prefix agg_gbmO
python src/fit_agg_gbm.py runs/cv_AB${TAG}d${k}_v5 --table $TB --seed $k --no-check --chan runs/cv_AB${TAG}o${k} --extras --nset 5,10,15,20 --out-prefix agg_gbmON
# 測試預測：5 條管線一起給，各自預測後機率平均；agg_gbmO 與 agg_gbmON 各跑一次；--skip-kata 沿用已抽好的測試特徵
python src/predict_stack.py --tests $(ls tests/rank_prediction_test_*.csv) --stack runs/cv_AB${TAG}d{0,1,2,3,4}_v5 \
  --cnn-ckpt runs/v5_policy/best.pt --workdir data_proc/test_feats --skip-kata \
  --profiles rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d --profiles2 \
  --agg gbm_pool --prior-target natural --agg-prefix agg_gbmO --out submission_agg_gbmO${TAG}.csv

# 兩組集合模型，各 5 個 seed：runs/cv_AB${TAG}d${k}_v5/qset_s*.pt、qsetN_s*.pt 與 <prefix>_meta.json
# 第一個參數是完整 stacker 的目錄，--table 給訓練該 stacker 的同一批表，--chan（必填）給同表、同 fold 的對手通道 stacker
python src/fit_qset.py runs/cv_AB${TAG}d${k}_v5 --table $TB --chan runs/cv_AB${TAG}o${k} --seeds 5 --seed $k
python src/fit_qset.py runs/cv_AB${TAG}d${k}_v5 --table $TB --chan runs/cv_AB${TAG}o${k} --seeds 5 --seed $k --nset 5,10,15,20 --out-prefix qsetN
# 集合模型的測試預測：與上面的 predict_stack.py 相同，只換 --agg qset 與 --agg-prefix（qset、qsetN 各跑一次）
python src/predict_stack.py --tests $(ls tests/rank_prediction_test_*.csv) --stack runs/cv_AB${TAG}d{0,1,2,3,4}_v5 \
  --cnn-ckpt runs/v5_policy/best.pt --workdir data_proc/test_feats --skip-kata \
  --profiles rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d --profiles2 \
  --agg qset --prior-target natural --agg-prefix qset --out submission_qset${TAG}.csv
```

- `predict_stack.py` 讀到 `<stacker>/<prefix>_meta.json` 就自動帶入對手通道 stacker 與彙總特徵，並印出 `5 pipelines, 25 question models, opponent channel in 5, extras in 5`；數字不是這樣就是題目模型或對手通道沒對上。沒有 meta 的舊題目模型（`agg_gbm_s*.txt`、`agg_gbmN_s*.txt`）照題目特徵 version 1 運作。
- 集合模型（`fit_qset.py`）：預設值就是正式設定（d 96、2 層、dropout 0.2、lr 1e-3、2000 步、每 100 步在留出的 15% 玩家上檢查並留最好的一步；訓練題局數 1–20，`--nset 5,10,15,20` 只抽這四種）。`--out-prefix` 預設 `qset`，第二組用 `qsetN`。`--chan` 的對手通道 stacker 必須與完整 stacker 來自同樣的表與 fold（不同會 assert 失敗）。固定對稱管線用 `--table data_proc/kata_gamesF.pkl`、stacker `runs/cv_ABf_v5`、`runs/cv_ABfr{1..4}_v5`、`--chan runs/cv_ABfo$k`，測試預測用 `--workdir data_proc/test_featsF`；C3 管線在第二次測試抽取上的預測用 `--workdir data_proc/test_feats2`（輸出 `submission_qsetC3b.csv`）。其他選項：`--d`、`--layers`、`--drop`、`--steps`、`--every`、`--bs`、`--lr`、`--wd`、`--noise`、`--device`；`--max-hd 1`（訓練題只從 HD ≤ 1 的局抽）與 `--same-colour`（訓練題同一執色；`fit_agg_gbm.py` 也有）11/06 都量過沒有增益，預設關閉、不使用。
- `fit_qset.py --crossval`：不存模型，改成按 stacker 的玩家 5 折交叉擬合，在模擬題（每位玩家 3 題，局數照 `--nset` 或 1–20）上印一行 OOF 分數與 logloss。
- `predict_stack.py --agg qset`：每條 stacker 目錄都要有 `<prefix>_meta.json` 與 `<prefix>_s*.pt`（meta 記錄對手通道 stacker 的路徑、token 的正規化參數與模型大小），正常時印出 `5 pipelines, 5 set models each`。`--agg-prefix` 一定要給 `qset` 或 `qsetN`（預設值 `agg_gbm` 是 GBM 的前綴）。
- **題目層級的評估**（11/06 起優先用這支）：`python experiments/qset_big.py SEED [k] [MODE] [TAG] [REF]`。全部 8,007 位玩家各出 2 題（局數 5/10/15/20，共 16,014 題），題目 GBM（正式設定兩組，每折 5 seed）與集合模型（兩組，每折 3 seed）按玩家折交叉擬合，印出各自、兩組平均與 GBM × (0.75 / 0.5 / 0.33) + 集合模型的 micro、macro、logloss、分局數分數，以及對正式 GBM 的配對差與 95% 區間（按玩家 bootstrap，半寬約 0.003）；題目機率存在 `data_proc/exp/qbig/`（已有快取檔的那一組會直接讀，不重算）。只適用於 C3 之後的管線（舊 A+B 管線沒有這些局的輸出）；需要 GPU（腳本裡寫死 `cuda`）。五個參數（11/06 下午由三個擴充成五個）：
  - `SEED`：評估題的抽樣 seed。`k`（預設 0）：該組的第幾條管線。
  - `MODE`（預設不設；字母可以併用，例如 `te`、`es`、`esS`）：
    - `-`：佔位，等於不設模式——評估題與訓練題都用全部棋局。要給後面的 TAG / REF 又不想設模式時用。
    - `e`：評估題只用 HD ≤ 1 的局（測試集沒有 HD ≥ 2 的局；15,648 題），題目模型照正式流程用全部棋局訓練。
    - `t`：訓練題也只用 HD ≤ 1 的局（與 `e` 併用成 `te`）。
    - `s`：評估題同一執色，比照測試題——每題隨機選一個執色，該色不足 5 局時用另一色。
    - `S`：訓練題也同一執色（每道訓練題隨機選一色）。
  - `TAG`（預設 `C3`；`C3`｜`D1`｜`D2`）：評估哪一組管線，`runs/cv_AB<TAG>d{k}_v5` + `runs/cv_AB<TAG>o{k}`；題目模型用該組自己的表訓練。腳本開頭另記了 `MC3` / `NC3`（`MD1` …）這類代號，是 `experiments/nn_stack.py` 做出的假管線（單局 MLP 與 stacker 平均／取代 stacker），只在單局 MLP 的實驗用過。
  - `REF`（預設 `C3`）：評估題取自哪條管線的棋局。預設一律從 C3 管線的棋局、照 C3 的列順序抽，所以各 TAG 回答完全相同的題目，可以配對比較管線。D1 / D2 每人 30 / 40 局，要出 15 / 20 局的同色題時才把 REF 改成 `D1` / `D2`。
  - 例：`qset_big.py 0 0`（全部棋局）；`qset_big.py 0 0 e`（測試題型）；`qset_big.py 0 0 e D1`（D1 管線，與 C3 同一批評估題）；`qset_big.py 0 0 es` 與 `qset_big.py 0 0 esS`（同色評估題上，混色題訓練對同色題訓練）；`qset_big.py 0 0 es D1 D1`（評估題改取 D1 的棋局）。
  - 11/06 的結果：`runs/qbig_0.out`（全部棋局）、`runs/qbig_hd.out`（`e` 與 `te`）、`runs/qbig_D1.out`（D1 對 C3）、`runs/qbig_color_C3.out`（同色題）。
- **評估的比較工具**（只讀 `data_proc/exp/qbig/` 的快取，不重訓）：
  - `python experiments/qbig_cmp.py SEED K MODE TAG [TAG ...]`：同一批評估題上，各 TAG 的正式形式（題目 GBM 兩組 × 0.5 + 集合模型兩組 × 0.5）配對比較；MODE 給 `-`、`e` 或 `te`。例：`qbig_cmp.py 0 0 e C3 D1`。
  - `python experiments/qbig_any.py SEED K SPEC0 SPEC1 ...`：比較任意幾組共用評估題的快取，印出每組的題目 GBM、集合模型與各半平均，以及對 SPEC0 的差。`SPEC = TAG/SUFFIX`，SUFFIX 是 MODE，REF 不是 C3 時再接 `R<REF>`。例：`qbig_any.py 0 0 C3/es C3/esS`；REF 是 D1 時的 SPEC 寫成 `D1/esRD1`。評估題不同的兩組會 assert 失敗。
  - `python experiments/qbig_part.py TAG [TAG ...]`：長評估還沒跑完時，只比已算完的部分（題目 GBM、集合模型分開），固定對 C3、seed 0、管線 0、模式 `e`。
  - `bash experiments/run_qbig_dx.sh D1|D2 [k=0]`：等該階段第 k 條管線的完整 stacker 與對手通道 stacker 都出來，就跑 `qset_big.py 0 k e <TAG>`，再用 `qbig_cmp.py` 與 C3 配對；結束印 `QBIG_<TAG>_DONE`。11/06：`bash experiments/run_qbig_dx.sh D1 0 > runs/qbig_D1.out 2>&1`。
  - `bash experiments/run_qbig_color.sh [TAG=C3] [REF=C3] [k=0]`：同色評估題（HD ≤ 1 的局）上，混色題訓練（正式，模式 `es`）對同色題訓練（`esS`），再用 `qbig_any.py` 配對；結束印 `QBIG_COLOR_<TAG>_DONE`。11/06：`run_qbig_color.sh C3` → `runs/qbig_color_C3.out`（結論：同色題訓練不採用）；`run_qbig_color.sh D1 D1 0`（每人 30 局，同色大題較多；20:28 起以低優先權執行，21:40 完成）→ `runs/qbig_color_D1.out`：15,312 道同色題上 GBM + 集合 +0.0005 [−0.0026, +0.0033]，大題的結論相同，不採用。
- **11/06 的兩支分析腳本**（不產生提交檔，也不在管線內）：
  - `python experiments/prior_pairs.py`：成對的公開上傳（natural 對 α = 0.5、natural 對 uniform）對「測試集級別分布」有多少鑑別力。讀 `data_proc/exp/qbig/` 裡 C3 管線 0、seed 0、模式 `e` 的快取（要先跑過 `qset_big.py 0 0 e`）與 `runs/cv_AB_v5/meta.json` 的 natural 先驗；依每種假設（natural、各級均等、MAP-EM 估計的分布）抽 400 題（5/10/15/20 局各 100），兩種解碼各算一次，模擬 3,000 次，印出公開分數差（改先驗 − natural）的平均與標準差、400 題中答案改變的題數、差為正的比例。結果見 PLAN 11/06 18:10、`REPORT.md` §4.20(d)。
  - `python experiments/prior_diag.py`：先驗診斷的判讀（11/07）。重建 `submission_qs.csv` 的總混合（16 個 `submission_*_probs.npz` 等權；會檢查能重現 `submission_qs.csv` 與 `submission_qs_uniform.csv` 的答案），對公開題中兩檔答案不同的 31 題，依「後驗除以 natural^λ」的各個假設抽真實級別 40 萬次，印出 uniform 版 − natural 版的期望差、觀察值（0.7310 − 0.7486）的 z 與概似比。只用自己模型的後驗與一個公開分數，不讀任何測試標籤。
  - `python experiments/d2_check.py`：提交檔檢查（800 列、題號、順序、標籤）與候選檔之間的差異題數、公開／私有的期望差、模型自估分數；用機率檔重建 `d2q` / `d1q` / `qs` 的總混合並確認重現答案（11/07）。
  - `bash experiments/run_player_curve.sh`：玩家數學習曲線（11/07）。`stack_cv.py --train-frac 0.5` 與 `PFRAC=0.5 qset_big.py 0 0 e P50C3` 讓 stacker 與題目模型只用 50% 的玩家（`rng(777)` 排列的前段，巢狀），評估題不變；結束用 `qbig_cmp.py 0 0 e C3 P50C3 P25C3` 配對。輸出 `runs/player_curve.out`。
  - `bash experiments/run_profile_ablation.sh`：humanSL 中間段位 profile 的消融（11/07）。三組 stacker（`--feat-drop` 拿掉 `post` 與 3k 或 1k 的特徵）→ `qset_big.py 0 0 e X0C3|X3C3|X1C3` → 配對。輸出 `runs/profile_ablation.out`。
  - `python experiments/style_feats.py --tables data_proc/kata_games{A,B_val,B_tr,C1,C2,C3}.pkl --out data_proc/exp/sty`：手工棋風特徵（11/07）：numba 重播 `data_proc/v11` 的 packed 棋譜，每局雙方各 27 個特徵（`t_sty_*` / `o_sty_*`）加到表上另存；`--check 6000` 抽查重播與標籤相關。`bash experiments/run_style.sh` 用這些表訓練 `cv_ABS1C3d0_v5` / `cv_ABS1C3o0` 並評估（`runs/style.out`）。
  - `python experiments/twin_detect.py`：測試題之間的同一玩家偵測（11/07）：配對 LightGBM（|Δz| + 開局指紋）在訓練玩家的假題對上訓練，測試題型的虛無分布對照；`experiments/dup_check.py` 是較弱的指紋版。
  - `python experiments/hsl_meta_probe.py`：humanSL metadata 條件探測（E01）：PyTorch 檢查點（`src/hsl.py` 白名單載入）在 6,000 局上算 7 種 metadata × 11 profile 的 log p，5 折 LightGBM 比單局 acc；輸出 `runs/hsl_meta.out`、`data_proc/exp/hsl_meta/`。
  - `bash experiments/run_e03.sh`：E03（逐手特徵表 `data_proc/exp/v1/` + `hd1_signed` + `--fold-seed 1`）。`QLOSS=ord|mt|mt0|mtb python experiments/qset_big.py 0 0 e C3`：序數損失／多任務集合模型的大型評估（快取加後綴）；`experiments/run_mt_ablation.sh` 是 E10 的消融。
  - `bash experiments/chain_mt_sub.sh [W=0.5] [WM=0.5] [out=submission_d1qm.csv] ["2 1 1 1"]`：第三集合族（`src/fit_qset.py --mt`，`qsetM`／`qsetMN`）在 D1／C3／C1／固定各 5 條管線上訓練 → 兩次測試抽取預測 → 與 `submission_d1q.csv` 同權重混合；`predict_stack.py --agg qset` 依 `*_meta.json` 的 `mt` 自動用 `src/qset_mt.py` 的模型。`bash experiments/run_cap.sh`：E09 驗證（題目 GBM 訓練題大小封頂 20 的 harness 配對）。
  - `python experiments/d1qm_check.py [W] [WM] [檔名]`：多任務候選檔的檢查（重現 blend、對 d1q／d2q 的差異與期望分差）；`bash experiments/chain_e02.sh`：E02 固定對稱重抽鏈（`runs/e02.out`）；`bash experiments/run_cpol.sh`：E11 先導（`experiments/hsl_cpol.py train|probe`，`runs/cpol.out`）；`bash experiments/run_reps.sh`：QREPS=18 驗證（`runs/reps.out`）；`python experiments/label_noise_diag.py`：E05 診斷；`python experiments/qlin_big.py 0 0 e C3`：線性題目族 E13（`runs/qlin_C3.out`）；`python experiments/bcts_check.py C3`：BCTS 類別偏置 E14（`runs/bcts_C3.out`）；`python experiments/e02_prod.py`：FC3 進正式候選的配對比較（`runs/e02_prod.out`）；`python experiments/hsl_cpol_post.py`：E11 事後量尺（`runs/hsl_cpol_post.out`）。
  - `bash experiments/chain_review_es.sh`／`python experiments/es_mt0_cmp.py`、`python experiments/qbig_kavg.py`、`bash experiments/run_nobest.sh`、`bash experiments/run_own.sh`／`python experiments/own_cmp.py`、`bash experiments/run_sd.sh`／`python experiments/sd_cmp.py`（E16 自蒸餾，`REPORT.md` §4.27）：11/08 審查補量（同色題上的 mt0、五管線平均、NBC3 去 `*_best*` 特徵、E15 C1／F 外推；`REPORT.md` §4.26）。`OWN=1 python experiments/qset_big.py 0 0 e C1|F`：C1／F 管線以自己折的第一層模型補表外局的證據回答 C3 題。
  - 11/11（`REPORT.md` §4.28）：`python experiments/swap_table.py A B_val B_tr C1 C2 C3`／`swap_evidence.py <run> …`（對手視角的特徵表與證據）、`SWAP=<run>`／`SDG=0.5`／`QLOSS=mt0 SDM=0.5`／`QS=5,10,20,30,40`（`qset_big.py` 的新開關）、`python experiments/batch_cmp.py`、`natmix_weights.py`、`bash experiments/run_mtconf.sh`＋`mtconf_cmp.py`（F* 預登記驗證）、`run_esS.sh`／`run_esS2.sh`＋`ess_cmp.py`（同色題訓練）、`run_long.sh`（長題）、`pool_sim.py`（候選庫配對模擬，只用訓練資料）、`make_blend.py a b c 檔名`（以其他族權重重建提交檔）。
  - `python experiments/color_bias.py [k=0] [TAG=C3] [train=mixed|same]`：混色題訓練的題目 GBM（5/10/15/20 題型、正式設定、每折 2 seed，按玩家折交叉擬合）讀同色題有沒有方向性偏差。每位留出玩家出三種同樣大小的評估題（混色、全黑、全白；HD ≤ 1 的局；5 局與 10 局兩種大小，只收兩種執色各有足夠局數的玩家），在玩家內配對，印出期望級別的差、分數與 logloss；`train=same` 改用同色的訓練題。只用 CPU（LightGBM，6 執行緒）。結果見 PLAN 11/06 18:35、`REPORT.md` §4.20(e)、(f)。
- 每次 `predict_stack.py` 會在 `--out` 旁邊寫 `*_probs.npz`（題目機率），`blend_subs.py` 平均的是這些檔。不加 `--skip-kata` 就會先抽 KataGo 特徵到 `--workdir`（`chain_test2.sh` 的第一個指令就是這樣抽第二次）；固定對稱另設 `KATA_CFG=an_fixed.cfg`。
- `--profiles` 給全部 11 個、`--profiles2` 留空：特徵表是單一 pass、11 profile（PLAN 11/02 晚）。
- 假測試：`src/make_fake_test.py` 產生 `data_proc/fake_test/`（20 題），`--score sub.csv` 評分；`chain_opp_sub.sh` 裡有乾跑的寫法（`--tests data_proc/fake_test/rank_prediction_test_public.csv --workdir data_proc/fake_test/work --skip-kata`）。假測試的玩家在訓練集內，分數只當流程檢查。
- 逐手 token 模型（`seq_train.py`）不在提交流程內。若要用：只能用固定對稱抽取的 token（`data_proc/seq/F.npz`），採用前先跑 `experiments/seq_test_check.py` 比對測試集與留出折的行為（PLAN 11/05 16:25 的洩漏事件）。
- 已上傳的檔與公開分數記在 `submissions/`（`scores.csv`）。排名看最後一次上傳。
- 後備：只給一組管線、不混合也能出檔（上面的 `predict_stack.py` 指令本身就寫出 `submission_agg_gbmO<TAG>.csv`）；`--agg lr_pool`（題目層級邏輯迴歸）、`--agg prior_once`（不用第二層模型）仍可用。

### 1b. 對手身分通道（E29，11/15；`REPORT.md` §4.30）

```bash
PY="python -I"; export AICUP_PROC=$PWD/data_proc/v11
# (1) 身分辨識網路：只用玩家代號（不用等級標籤），輸入棋局前 40 手；按棋局 5 折交叉擬合，任何一盤棋的對手側只由沒看過它的網路評分
$PY experiments/idnet.py t0                                   # 第一版（256 維 4 層、12 輪，約 30 分鐘）→ data_proc/exp/idnet/oid_t0.npz、t0_fold{k}.pt
for k in 0 1 2 3 4; do ID_D=384 ID_LAYERS=6 $PY experiments/idnet2.py t2 40 40 5 $k; done   # 加強版（384 維 6 層、40 輪；獨佔 GPU 每折約 40 分鐘）
$PY experiments/idnet_feats.py t2w t2:384:6                   # 由權重重算每局特徵（不用 EM 玩家先驗；測試棋局逐網路出一份）→ oid_t2w.npz
#     idnet3.py 是整理後的版本（設定存檔、可選自訓練）；模型與評分函式在 idnet_lib.py
# (2) 第一層通道：每局 12 個身分特徵 + 讓子 + 執色 → LightGBM → 本人等級後驗，按玩家折交叉擬合；
#     替每條管線寫一個通道資料夾 runs/cv_AB<組>oid<tag><k>（oof.npz、test.npz、meta.json）
$PY experiments/oid_stack.py data_proc/exp/idnet/oid_t0.npz t0 D2,D1,C3,C1,F 0,1,2,3,4
# (3) 同色題 harness（基準＝同一批題目不加通道）與合併比較
XCH=runs/cv_ABD2oidt00 XTAG=oid $PY experiments/qset_big.py 0 0 es D2 D2     # 另兩個：D1（0 0 es D1 D1）、D2 s1k1（1 1 es D2 D2，XCH=...oidt01）
$PY experiments/qinfo_cmp.py oid; $PY experiments/oid_cmp.py oid2 oid        # 對不加通道；新舊兩版通道配對比較
# (4) 正式建置：20 條管線各訓練帶通道的題目模型（新前綴，不動既有模型）→ 24 個測試機率檔 → 混合（先重現 d1q）→ 體檢
bash experiments/chain_oid_sub.sh t0 Y submission_d1qy.csv    # agg_gbmY／YN、qsetY／YN；約 3.5 小時（測試預測占 2 小時，CPU 配額是瓶頸）
$PY experiments/precheck_oid.py submission_d1qy.csv agg_gbmY,agg_gbmYN qsetY,qsetYN data_proc/exp/idnet/oid_t0.npz
# (5) 第二版（t2）與段位輪廓：先在 harness 比「t2」與「t2 + 段位輪廓」，再只為勝出的通道建置一次
bash experiments/chain_oid_t2h.sh                             # 等 t2 五折 → idnet_feats.py t2w → 通道 t2w／t2wp（OID_PROFILE=1）→ 六個 harness（XTAG oid2／oid2p）→ oid_cmp.py
OID_PROFILE=1 $PY experiments/oid_stack.py data_proc/exp/idnet/oid_t2w.npz t2wp D1,C3,C1,F 0,1,2,3,4
bash experiments/chain_oid_sub.sh t2wp Z submission_d1qz.csv  # 前綴 Z；同前綴若已有別的通道的模型會拒絕執行
$PY experiments/precheck_oid.py submission_d1qz.csv agg_gbmZ,agg_gbmZN qsetZ,qsetZN data_proc/exp/idnet/oid_t2w.npz
$PY experiments/make_hyst.py submission_d1qz_probs.npz submission_d1qzh.csv 0.0385   # 保守版：維持 d1q 的答案，除非新答案的期望分數高出 δ（δ = harness 的 0.05 × 邊際比例 0.77）
# 無標籤的診斷（不改任何答案）：洩漏擾動測試、通道銳利度、題目層級統計、自估增益（harness 上等於實際增益）
$PY experiments/diag_1115/profile_leak_test.py; $PY experiments/diag_1115/chan_transfer.py t0 t2w t2wp; $PY experiments/diag_1115/q_chan_stats.py
$PY experiments/diag_1115/selfest_gain.py oid2p oid; $PY experiments/diag_1115/selfest_prod.py Z Y
# (6) 之後的辨識網路（例：t5 = 384 維 6 層 40 輪 + 圍棋特徵輸入）：逐折訓練，再跑通用的 harness 流程（XTAG 由通道標籤導出）
for k in 0 1 2 3 4; do ID_AUX=1 ID_D=384 ID_LAYERS=6 ID_CPROTO=0 $PY experiments/idnet3.py t5 40 $k; done
bash experiments/chain_oid_h.sh t5 t5w oid2p 1                # → 通道 t5wp、XTAG oid_t5wp，與 oid2p 配對比較
```

- **段位輪廓**（`OID_PROFILE=1`；`experiments/diag_1115/rank_profile.py`）：被認出的對手不只用他的標籤，而是用他在訓練集內「遇到的人的標籤分布」（互先與讓先局、兩個方向的確信辨識）。按玩家折交叉擬合——算某折玩家的特徵時，輪廓裡不含任何該折玩家的標籤；測試列用五個交叉擬合版本的平均。
- **逐網路的測試路徑**：通道資料夾的 `test.npz` 若有 `probs_f`（每個辨識網路一份通道輸出），`src/predict_stack.py` 會讓題目模型對每個網路各跑一次、再平均題目層級的後驗（訓練列的特徵來自單一網路，這樣輸入同分布）；`AICUP_XCH_PERNET=0` 可退回平均輸出。
- **通道價值的量法**：`experiments/diag_1115/chan_value_cond.py`（以本人側與對手側 KataGo stacker 的折外後驗為條件）；`transfer_ratio.py`（測試／訓練對手側確信比例，無標籤）。
- `idnet3.py` 的其他開關：`ID_AUX=1`（由手順算出的相對位移、線高、3×3 棋形）、`ID_FOLD=player`（按玩家折交叉擬合，僅供對照）、`PSEUDO=`（自訓練；量過無益）。

- 正式程式的開關：`src/fit_agg_gbm.py --xch <通道資料夾...>`、`src/fit_qset.py --xch ...`（預設關閉；不帶時與既有模型逐位元相同），`src/predict_stack.py` 由模型 meta 的 `xch` 自動讀通道資料夾的 `test.npz`。
- 診斷腳本在 `experiments/diag_1115/`：對手是否在名單內（`test_closure.py`、`closure.py`）、測試玩家本人／其他棋是否在訓練集（`own_side2.py`、`lookalike.py`、`hidden_games.py`，結論皆否）、增益對確信對手數（`gain_by_conf.py`）、辨識率對棋局數（`acc_by_games.py`）、通道資訊量與特徵設計（`chan_value.py`、`feat_design.py`）、測試端兩種路徑（`test_path.py`）。
- 只用競賽二的訓練集與測試題本身；把匿名棋局連到匿名玩家代號，不涉及真實身分；辨識網路與通道都不以測試資料訓練。

### 1c. 中盤著手的辨識（E35，11/15 夜；`REPORT.md` §4.31）

```bash
PY="python -I"; export AICUP_PROC=$PWD/data_proc/v11
# (1) 第 41–240 手每一手的三個局部特徵（訓練 963,579 局 + 測試 10,000 局，同一個函式；CHECK=1 與參考重播核對）
CHECK=1 $PY experiments/nbmid_feats.py                        # → data_proc/exp/nbmid/feats_p240.npz、feats_test_p240.npz（約 2 分鐘，CPU）
# (2) 樸素貝氏融合（GPU，五折約 2 分鐘）：輸出與 idnet_feats.py 同格式；NB=0 時重現 oid_t25w.npz
$PY experiments/idnet_nbfuse.py t25nb t2:384:6,t5             # → data_proc/exp/idnet/oid_t25nb.npz、t25nb_fuse.json（各折另一半樣本的辨識報告）
# (3) 中盤網路 m1：每一手一個 token（9×9 局部棋盤 + 局部特徵，不含絕對座標），Transformer → CosFace；只用玩家代號，按棋局折交叉擬合
$PY experiments/midnet_lib.py                                 # 著手與「每顆子被提掉的手數」→ data_proc/exp/nbmid/md_p240.npz、md_test_p240.npz
for k in 0 1 2 3 4; do $PY experiments/midnet.py m1 20 $k; done            # 256 維 4 層、每方 64 手、20 輪；每折 30–55 分鐘
MID=m1 $PY experiments/idnet_nbfuse.py t25nbm t2:384:6,t5     # 融合（多一個擬合權重）→ oid_t25nbm.npz
#     第二版（midnet2_lib.py / midnet2.py）：特徵全部由著手即時算出、手數範圍第 3–320 手；MID=m1,m2 可同時融合多個
# (4) 量尺與把關（都不用測試標籤）
$PY experiments/diag_1115/chan_value_cond3.py data_proc/exp/idnet/oid_t25w.npz:t25 data_proc/exp/idnet/oid_t25nb.npz:t25nb data_proc/exp/idnet/oid_t25nbm.npz:t25nbm
$PY experiments/diag_1115/pair_memory4.py data_proc/exp/idnet/oid_t25nb.npz:t25nb data_proc/exp/idnet/oid_t25nbm.npz:t25nbm    # 配對記憶：0.200 = 沒有
$PY experiments/diag_1115/transfer_ratio.py data_proc/exp/idnet/oid_t25w.npz:t25 data_proc/exp/idnet/oid_t25nbm.npz:t25nbm     # 測試／訓練的確信比例
# (5) harness 與正式建置（與 1b 相同的腳本，換 tag 與前綴；D2 組另一支腳本，須在主腳本之後）
bash experiments/chain_oid_h.sh t5 t25nbm oid_t25nbp 1        # 通道 t25nbmp、XTAG oid_t25nbmp，對 oid_t25nbp 配對
OID_PROFILE=1 OMP_NUM_THREADS=6 $PY experiments/oid_stack.py data_proc/exp/idnet/oid_t25nbm.npz t25nbmp D2,D1,C3,C1,F 0,1,2,3,4
bash experiments/chain_oid_sub.sh t25nbmp V submission_d1qv.csv && bash experiments/chain_oid_sub_d2.sh t25nbmp V
$PY experiments/make_blend_info.py submission_d1qv2.csv D2:1,D1:2,C3:1,C1:1,F:1 agg_gbmV,agg_gbmVN qsetV,qsetVN
$PY experiments/precheck_oid.py submission_d1qv2.csv agg_gbmV,agg_gbmVN qsetV,qsetVN data_proc/exp/idnet/oid_t25nbm.npz D1,D1b,C3,C3b,C1,F,D2,D2b submission_d1qw2.csv
```

- 樸素貝氏表、融合參數、中盤網路都只用玩家代號，按棋局折交叉擬合（與開局網路同一組折）；測試棋局只被評分。
- 融合參數以「沒看過的本人側」的一半擬合、另一半報告（top-1、NLL、把握度 > 0.9 的比例與精確度、遮掉真實玩家後的誤認率）。


**11/16 新增（m2、對稱平均、角色輪廓、多臂 harness）：**

```bash
# 第二版中盤網路 m2（384 維 6 層、第 3–320 手、每方 96 手；每折 1.5–2.8 GPU 小時）
MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96 python experiments/midnet2.py m2 20 <fold>
# 五折融合：開局網路 t2＋t5、樸素貝氏、m1、m2；推論時平均 4 個盤面對稱（只作用在 m2 級網路）
MID=m1,m2 MID_TTA=4 python experiments/idnet_nbfuse.py t25nbm12 t2:384:6,t5      # -> data_proc/exp/idnet/oid_t25nbm12.npz
# 把關（都不用標籤）：配對記憶、增量轉移比
python experiments/diag_1115/pair_memory4.py data_proc/exp/idnet/oid_t25nb.npz:t25nb data_proc/exp/idnet/oid_t25nbm12.npz:m12
python experiments/diag_1116/oid_transfer_len.py data_proc/exp/idnet/oid_t25nb.npz:nb data_proc/exp/idnet/oid_t25nbm12.npz:m12
# harness 的一臂（既有辨識檔 + 指定通道標籤；通道選項由環境變數帶入；標籤要以字母結尾、不可重複使用）
OID_OOF_SEEDS=3 OID_PROFILE_ROLE=1 bash experiments/chain_oid_h2.sh data_proc/exp/idnet/oid_t25nbm12.npz m12r oid_t25nbmp
OID_OOF_SEEDS=3 OID_PROFILE_MGF=1  bash experiments/chain_oid_h2.sh data_proc/exp/idnet/oid_t25nbm12.npz m12p oid_t25nbmp
python experiments/oid_cmp.py oid_m12r oid_m12p; python experiments/diag_1116/oid_cmp_hd.py oid_m12r oid_m12p   # 兩臂配對；依題目的讓先比例分層
# 角色輪廓的檢查（關閉開關與舊程式逐位元相同、標籤重抽的洩漏測試）
python -I experiments/diag_1116/role_profile_checks.py data_proc/exp/idnet/oid_t25nb.npz
```

整條流程（等 m2 → 融合 → 紅線 → harness 兩臂 → 重建 R3）寫在 `experiments/chain_h2_r3.sh`（當時複製到 `runs/` 執行；草稿在 PLAN 11/16 04:48）。

**R6（11/19）的辨識網路訓練較長**：`$PY experiments/midnet.py m1L 60 $k`（每折約 2.3 GPU 小時，四折同時跑各約 5.7 小時）、`MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96 $PY experiments/midnet2.py m2L 40 $k`（約 18 GB、每折約 5.5 小時；兩折可同時跑）。之後 `bash runs/chain_r6.sh`（`experiments/chain_r6.sh` 的副本）：融合 `MID=m1L,m2L MID_TTA=4 … idnet_nbfuse.py t25nbm1L2L` → 紅線 → harness 臂 `oid_mLr` 與 `experiments/diag_1118/r5form_cmp.py oid_mLr oid_m12r` → 通道 `mLr`、題目模型前綴 X → `submission_d1qx5.csv`（約 3.5 小時）。

**R7（11/21 02:46 上傳）＝R6 再讓 m2 多訓練一個學習率週期**：先 `cp experiments/queues/queue_wr.sh runs/`（`runs/*.sh` 不進 git，repo 裡的原件在 `experiments/queues/`），再 `bash runs/queue_wr.sh m2W m2L "1 2"`（即每折 `MD_FAST=1 MD_INIT=m2L MD_D=384 MD_LAYERS=6 MD_HID=1024 MD_K=96 $PY experiments/midnet2.py m2W 40 $k`：載入 `m2L_fold$k.pt`、再跑一個 40 輪的 OneCycle 週期；`MD_FAST=1` 是數學相同的快速訓練步，約 14 GB、單獨跑每輪約 98 秒，三折並行每折約 3 小時）。之後 `bash runs/chain_r7.sh`（`experiments/chain_r7.sh` 的副本）：融合 `MID=m1L,m2W MID_TTA=4 … idnet_nbfuse.py t25nbm1L2W` → 紅線 → harness 臂 `oid_mWr` 與 `r5form_cmp.py oid_mWr oid_mLr` → 通道 `mWr`、題目模型前綴 T → `submission_d1qt5.csv`。注意：鏈執行期間顯示卡上不要再放第三個辨識網路訓練（11/20 一個 harness 評估因此記憶體不足；`experiments/queues/r7_harness_repair.sh` 是當時補跑被跳過步驟的腳本）。`experiments/chain_r8.sh`、`chain_r9.sh` 是第三、第四個週期（m2X、m2Y）的同一條鏈。

**目前版本（R9，11/21 14:01 上傳）＝m2 共四個週期**：`bash runs/queue_wr.sh m2X m2W "0 1 2 3 4"`，完成後 `bash runs/queue_wr.sh m2Y m2X "0 1 2 3 4"`（每折每個週期單獨跑約 2.2 小時；兩折並行各約 2.9 小時）。之後 `bash runs/chain_r9.sh`（`experiments/chain_r9.sh` 的副本；它會先等 R8 的鏈結束，單獨重現時把第一行的等待拿掉）：融合 `MID=m1L,m2Y MID_TTA=4 … idnet_nbfuse.py t25nbm1L2Y` → 紅線 → harness 臂 `oid_mYr` 與 `r5form_cmp.py oid_mYr oid_mWr` → 通道 `mYr`、題目模型前綴 R → `submission_d1qr5.csv`（07:01 開始、10:55 建完，約 4 小時）。R8（m2X，前綴 S）沒有採用，`submission_d1qs*.csv` 不是候選檔。

**從頭重現最後版本的順序**（每一步的指令見上面各節）：
1. 前處理：`src/parse_sgf.py`（v1.1）、選局與 KataGo 抽取（§3；A–D 輪的串接腳本 `scripts/rebuild_round_a.sh`、`scripts/chain_round_b.sh`、`experiments/chain_round_c.sh`、`experiments/chain_round_d.sh`）、測試棋局的兩次隨機對稱與一次固定對稱抽取（§1）、`src/stack_features.py`。
2. CNN：`scripts/chain_v5.sh` 的 `v5_policy`（§4），再以 `src/cnn_game_logits.py` 算每局 logits。
3. 單局 LightGBM 與基礎題目模型：§1、§2（產生 `submission_d1q.csv` 這一版的各組管線與機率檔，後面的建置鏈會讀它們）。
4. 身分辨識器：t2、t5（§1b）、m1L、m2L（§1c 與 R6 段），再以 `experiments/queues/queue_wr.sh` 讓 m2 依序跑 m2W、m2X、m2Y。
5. 建置鏈：`experiments/chain_r6.sh` → `chain_r7.sh` → `chain_r8.sh` → `chain_r9.sh`（複製到 `runs/` 後執行）。每一版以當時採用中的版本作比較基準：`chain_r9.sh` 會等 `runs/chain_r8.out` 出現 R8_BUILT，等 m2Y 五折的佇列紀錄，並讀取 R7（`oid_mWr`）與 R8（`oid_t25nbm1L2X.npz`、`oid_mXr`）的結果；不照順序執行會停在等待或紅線檢查。建置鏈也會讀取較早版本的預測檔：`submission_d1q.csv` 這一版的機率檔、`submission_qs.csv` 的題目順序，以及前一條建置鏈的產物。從頭重現時它們都由前面的步驟寫在 repo 根目錄；從 Hugging Face 接續時它們在 `outputs/predictions/`，執行前移回 repo 根目錄。只作比較用的較早檔案（例如 `W3_CMP` 指定的 `submission_d1qt5_probs.npz`）不存在時會略過。已有輸出的步驟會被拒絕重跑（`chain_oid_h2.sh`、`chain_mt_build.sh`），重跑前要先移走舊的輸出。

**只驗證最後一步**：`python -I scripts/verify_final_submission.py` 由 `outputs/predictions/` 裡 48 個題目模型的測試預測檔重組答案，與 `submissions/` 裡上傳的檔案逐題比對（11/25 實測：800 題全部相同）。

### 2. 重訓 stacker

```
# 第 1 輪 + 第 2 輪合併成 8 個 profile，讓子局用 kata_hdfix 覆蓋
python src/stack_features.py --dirs data_proc/kata data_proc/kata2 --profiles 8k 1d 5d --profiles2 15k 4k 2k 3d 7d --fix-dirs data_proc/kata_hdfix --out data_proc/kata_games8.pkl
# 第 3 輪單獨就有 8 個 profile
python src/stack_features.py --dirs data_proc/kata3 --profiles 15k 8k 4k 2k 1d 3d 5d 7d --fix-dirs data_proc/kata_hdfix --out data_proc/kata_games3.pkl
# CNN 每局 logits（換了特徵表或封裝就要重算；用 v1.1 封裝讓讓子局的棋盤正確）
AICUP_PROC=data_proc/v11 python src/cnn_game_logits.py --ckpt runs/v4_libs_ema/best.pt --games data_proc/kata_games8.pkl --out data_proc/cnn_logits_v4_v11.npz
# 訓練與評估：可給多個表與多個 logits 檔；--eval-keys 固定用每人 4 局那批驗證題報分數；--balance 類別平衡；--seeds N 多 seed 平均
python src/stack.py --name k8r3_bal --table data_proc/kata_games8.pkl data_proc/kata_games3.pkl --cnn data_proc/cnn_logits_v4_v11.npz data_proc/cnn_logits_v4_r3_v11.npz --eval-keys data_proc/kata_games.pkl --balance
python src/calibrate.py runs/stack_k8r3_bal/val_group_probs.npz --balanced
```

### 3. 抽 KataGo 特徵

```
# 訓練局，每人 N 局，主網路 + 指定 profile
python src/kata_features.py --games-per-player 4 --profiles rank_8k rank_1d rank_5d --out data_proc/kata
# 只跑人類模型（省主網路算力），對既有特徵表裡的同一批局補 profile；--skip-done 可接續中斷的工作
python src/kata_features.py --keys data_proc/kata_games.pkl --skip-done --main-model b18c384nbt-humanv0.bin.gz --skip-main \
  --profiles rank_15k rank_4k rank_2k rank_3d rank_7d --out data_proc/kata2
# 避開已抽過的局再抽新的
python src/kata_features.py --games-per-player 2 --seed 1 --exclude-keys data_proc/kata_games.pkl --profiles ... --out data_proc/kata3
```

速度約每秒 700–1,100 次網路推論（GPU 共用時），每局約 220 手 × (1 + profile 數) 次。單局卡住超過 10 分鐘會跳過，不會整批崩潰。

### 4. CNN 訓練與評估

```
python src/parse_sgf.py && python src/make_split.py          # 只需做一次（v1.0 封裝）
python src/parse_sgf.py --raw data_raw/v11/training --out data_proc/v11 && cp data_proc/split.npz data_proc/v11/   # v1.1 封裝（含讓子）
python src/train.py --name v4_libs_ema --ch 160 --blocks 12 --epochs 36 --steps 2000 --bags 32 \
  --games-min 1 --games-max 4 --moves 12 --use-opp --libs --ema 0.9995 --workers 14 --lr 5e-4
python src/eval_full.py --ckpt runs/v4_libs_ema/best.pt --cap 48 --save runs/v4_libs_ema/val_probs.npz
python src/calibrate.py runs/v4_libs_ema/val_probs.npz
```

- **最後版本用的 CNN 是 `v5_policy`**，指令在 `scripts/chain_v5.sh`：上面的 v4 設定改為 30 輪，加上預測下一手的輔助 policy head（`--policy-w 1`），經 `scripts/run_exp.sh` 執行；每局 logits 由 `src/cnn_game_logits.py` 計算。

- 學習率不要超過 5e-4。10 層以上的網路在 2e-3 會崩成常數輸出（原因很可能是 flat head 的死 ReLU，見 PLAN 11/01；`--head pooled` 是替代方案）。
- 消融用 `scripts/run_exp.sh NAME [args]`（訓練 + 完整驗證 + 寫入 `notes/cnn_ablation.tsv`）；多個實驗排隊用 `notes/queue.txt` + `scripts/queue_worker.sh`（每個 worker 一個 GPU 程序，GPU_FRAC=0.3）。
  可用的訓練選項：`--sched cosine|cawr|wsd --t0 --tmult --eta-min --warm`、`--bagmix --bagmix-adj`、`--emd-w --ce-w`、`--drop-path`、`--opt sgd`、`--head pooled`、`--policy-w`（輔助下一手 policy head）、`--wd-filter`、`--libs`（可不配 `--use-opp`）。設計與假設見 `notes/experiments.md`。
- 一個 epoch 在獨佔 GPU 時約 12 分鐘，和其他任務共用時 15–60 分鐘。
- `eval_full.py --tta` 會做 8 倍對稱推論，全部假題目要好幾小時，評估時用 `--cap 48` 限制每局手數。
