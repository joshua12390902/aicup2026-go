::: {custom-style="ReportTitle"}
AI CUP 2026 秋季賽

圍棋棋力與風格預測競賽—競賽二：從圍棋棋譜預測玩家棋力等級報告
:::

<!-- HEADER: scripts/build_report_docx.py replaces this block with outputs/report_private/header.md (members, advisor; kept out of git) when that file exists -->
::: {custom-style="ReportInfo"}
隊伍：TEAM_11818

Private leaderboard：0.8238092 / Rank 1
:::
<!-- /HEADER -->

## 壹、環境

本作法在一台 Linux 伺服器上開發與執行：作業系統為 Ubuntu 24.04.4 LTS，硬體為一張 NVIDIA L40S GPU（46 GB 記憶體）、14 個 CPU 核心與 120 GB 主記憶體。程式語言為 Python 3.12.3。

主要套件與用途如下：PyTorch 2.14.1（CUDA 12.6、cuDNN 9.10）用於 CNN、身分辨識網路與集合式 Transformer 的訓練與推論；LightGBM 4.7.0 用於單局模型、對手身分通道與題目模型；NumPy 2.5.4、pandas 3.1.0、SciPy 1.18.1、scikit-learn 1.9.1 用於資料處理與交叉驗證切分；numba 0.68.1 只用於最後沒有採用的實驗；matplotlib 3.11.2 只用於繪圖。完整的套件版本列在程式碼的 requirements.txt。

外部程式為圍棋引擎 KataGo v1.18.2 的 analysis engine（CUDA 版；來源 https://github.com/lightvector/KataGo/releases，MIT 授權），以每手 1 次訪問、不搜尋的方式取得網路輸出。

最後版本使用的預訓練模型有兩個，都只做推論、沒有微調，授權皆為 KataGo Neural Network License（另有兩個預訓練模型只用於未採用的實驗，來源列於捌）：

1. KataGo 主網路 kata1-b18c384nbt-s9996604416-d4316597426，來源 https://media.katagotraining.org/uploaded/networks/models/kata1/ ，提供每手的 policy 機率、勝率與目數。
2. KataGo 人類棋風模型 b18c384nbt-humanv0，來源 https://github.com/lightvector/KataGo/releases/tag/v1.15.0 ，提供 11 個段位設定（15 級到 7 段）下實際落子的似然。

額外資料集：無。訓練只使用官方訓練集 v1.1（https://github.com/AILAB-NDHU/aicup2026-go-dataset ），預測只使用競賽二的官方測試題；沒有使用任何外部棋譜，也沒有使用競賽一的測試資料。開發與撰寫報告使用了生成式 AI 工具 Claude Code，使用方式與貢獻見捌。

## 貳、演算方法與模型架構

每道題目給同一位玩家 5、10、15 或 20 局同一執色的棋譜，要預測他屬於 D、C、B、A、1D–6D 共 10 級中的哪一級；答對得 1 分，差一級得 e⁻¹ 分。如圖 1，每一局棋產生三條段位證據（本人側、對手側、對手身分），再由題目模型把 n 局的證據合成一題的 10 級機率。

![圖 1　系統架構。圖中百分比為交叉擬合折外資料上的單局準確率或辨識率。](figures/architecture_zh.png){width=15.5cm}

**層 0：逐手分析。** 每局所有手都送 KataGo（Wu, 2019；maxVisits = 1），取得主網路的 policy、勝率與目數變化，以及人類棋風模型在 11 個段位設定下「實際落子」的機率，這是最強的訊號。另自行訓練一個 CNN（SE-ResNet（Hu et al., 2018），160 通道 × 12 blocks、6.5M 參數，21 個輸入平面，含預測下一手的輔助 policy head），輸出逐手 10 級 logits，每局取平均。

**層 1：單局模型。** 本人側把逐手輸出彙整成每局 349 個特徵（各段位似然與相鄰段位似然對比、失分與勝率損失在開局／中盤／官子的統計、對手著手的同類統計、CNN logits、讓子與執色），以 LightGBM（Ke et al., 2017）多分類（學習率 0.03、31 葉）得到每局後驗。對手側只用對手方的著手特徵與讓子、執色、手數，共 70 個特徵。對手每局不同，固定偏差約只有本人的一半。

**對手身分通道。** 訓練棋局的匿名對手大多也是 8,007 位訓練玩家之一，而平台配對讓雙方段位相近（互先局約八成同級或差一級）。我們訓練五個只用 player_id 為標籤的辨識器：兩個開局網路（前 40 手的絕對座標，Transformer 384 維 × 6 層）、中盤樸素貝氏（第 41–240 手的局部棋形頻率）、中盤網路 m1（9×9 局部棋盤，256 維 × 4 層）與全局網路 m2（第 3–320 手的 9×9 局部棋盤，384 維 × 6 層），網路皆以 CosFace（尺度 30、邊界 0.2）做 8,007 類分類。五者以 11 個參數的對數線性模型融合，單局辨識率 62%；把握度大於 0.9 時約 95% 認對。認出的對手再換成 37 個特徵：候選人後驗依其段位加總的 10 維分布與最大後驗、熵（12 個）、前五名候選人歷來對手的段位分布（段位輪廓，11 個）、依互先／讓先角色分開的分布（角色輪廓，12 個），以及讓子與執色（2 個），經 LightGBM 得到本人段位的後驗，單局準確率約 42%。

**層 2：題目模型。** 三個模型族：(1) 題目 GBM，169 個題目層級的彙總特徵，LightGBM（學習率 0.05、15 葉），5 個種子；(2) 集合式 Transformer（Lee et al., 2019），每局一個 66 維 token，96 維 × 2 層，平均與注意力池化；(3) 多任務集合式 Transformer，同一骨架改用門控注意力池化（Ilse et al., 2018），另加「同一玩家兩組不重疊局」的對比學習（Khosla et al., 2020；權重 0.3）與帶不確定度的段位迴歸（Nix & Weigend, 1994；權重 0.5），輸出為 0.7 × 分類機率 + 0.3 × 高斯段位分布。每個模型族以兩種訓練題抽法各訓練一份再平均。多局證據相加前先去掉單局模型的訓練先驗，最後只加回一次，避免先驗被計算 n 次。

**混合與決策。** 模型族權重為 0.4 : 0.3 : 0.3；五組訓練資料設定（每人最多 40、30、20、10 局的隨機對稱抽取 D2、D1、C3、C1，與固定對稱抽取 F）以 1 : 2 : 1 : 1 : 1 加權；每組 5 條管線只差隨機種子，D2、D1、C3 三組另平均兩次測試端抽取（伍），共 48 個題目模型的預測檔。最後取期望得分最高的段位：argmax_k [P(k) + e⁻¹(P(k−1) + P(k+1))]。

## 參、創新性

1. **把「對手是誰」當成第二條證據線。** 就我們所知，既有的棋力估計研究只看被評估者自己的著手（Chen et al., 2025；Kuboki et al., 2025）。我們注意到訓練棋局的匿名對手多半也是有標籤的訓練玩家，而平台配對讓雙方段位相近，於是以身分辨識（8,007 選 1）把每盤棋連到一位訓練玩家，再把他的段位與他歷來對手的段位分布轉成本人段位的證據。這條線與本人的著手無關，驗證分數由 0.739 升到 0.827，是本作法最大的單項貢獻。
2. **從著手習慣辨識玩家的網路設計。** 借用人臉辨識的邊界式損失 CosFace（Wang et al., 2018）訓練 8,007 類的棋風嵌入。開局網路看絕對座標（佈局偏好），中盤與全局網路只看以落點為中心的 9×9 局部棋盤並隨機套用盤面對稱（局部手法），兩類證據互補，融合後單局辨識率 62%。為了在全部 96 萬局上訓練，棋盤不逐手重播，而是預先算出每顆子被提掉的手數，在 GPU 上一次還原任意時刻的局部盤面（與逐手重播核對零差異）。
3. **雙重交叉擬合，避免讀取他人標籤時洩漏。** 辨識器按棋局分折（被辨識的那盤棋不在訓練裡）；由身分轉成段位證據的目標編碼按玩家分折，排除標籤來源與被評分者同折的樣本。另以兩項事前設定的檢查把關：辨識是否依賴「對手名下、對上本人的其他對局」，以及新增的辨識能力在測試棋局上保留多少。
4. **以現成的人類棋風模型的多段位似然作為棋力特徵。** Kuboki et al.（2025）已以多個段位的策略估計棋力；我們的差異是不訓練新的網路，直接把 KataGo 人類棋風模型在 11 個段位設定下對實際落子的似然當成 LightGBM 的特徵，由下游模型學習「這盤棋最像幾段的人下的」，並以對手側的同一組特徵作為獨立證據。
5. **去先驗再聚合與期望得分決策。** 多局證據相加前先去掉訓練先驗、最後只加回一次（Saerens et al., 2002），是題目層級最大的單一改善（當時的評估上，各級等權的分數 +0.046）；決策依評分規則取期望得分最高的段位（Elkan, 2001）。
6. **事前登記的驗證流程。** 每項改動先寫下採用條件，再在同一批模擬題上與現行版本配對比較；每個候選檔交付前由獨立的審查重現答案。

最後版本沒有修改任何外部資源：KataGo 的兩個網路只做推論，所有自訓練的模型都由我們設計並只以官方訓練集訓練。以官方訓練集微調人類棋風模型的檢查點只做過實驗，沒有增益，未採用（見捌）。

## 肆、資料處理

**資料概況。** 訓練集 1,000,000 局（每級 10 萬局、黑白各半），8,007 位玩家，每位玩家只屬於一個段位，每人局數中位數 51。測試集 800 題（公開、私有各 400 題），5、10、15、20 局的題各佔四分之一，共 10,000 局，同一題的棋譜都是同一執色。以手順雜湊比對，測試棋局與訓練棋局沒有重複。我們沒有刪除或更正任何標籤，也沒有增補外部資料。

**讓子棋的更正。** v1.1 的 SGF 以 HD[n] 標示讓子數。我們發現讓兩子以上的棋譜沒有擺上讓子，而且手順顏色全部反轉（第一個 ;B[..] 其實是白棋）。每個讓子數各抽 600 局重放，只有「星位擺上讓子 + 顏色反轉」完全沒有違規，因此依此修正後再送 KataGo（擺上讓子、白先、貼目 0.5）。受影響的局佔 3.6%，不修會把對手的著手當成本人的著手。測試集沒有讓兩子以上的棋。

**抽取範圍。** 全部 100 萬局都做 KataGo 分析成本太高（約 7,000 局／小時）。我們依序為每位玩家補足到 4、10、15、20、30、40 局，共分析 254,871 局，另以固定對稱重抽 55,706 局；學習曲線顯示每人 20 局之後就不再增益，瓶頸是玩家數而不是每人局數。身分辨識器不需要 KataGo，直接使用全部讓子 ≤ 1 的 963,579 局，以每局「記錄者那一方」的著手為樣本。

**資料擴增。** CNN 與中盤、全局網路（m1、m2）在訓練時隨機套用 8 種盤面對稱；中盤與全局網路每一步隨機抽取 64 或 96 手。題目模型的訓練題由單局模型的折外輸出即時抽出：每位玩家每次抽 6 題，一份局數在 1–20 均勻抽，一份只抽 5、10、15、20 局，以符合測試格式。

**模擬題（驗證集）。** 依測試格式建構：每題同一執色、讓子 ≤ 1、5／10／15／20 局；部分玩家的同色局不足 20 局，所以約 28% 的題介於 6–19 局。三個評估共 45,972 題（約 7,660 位玩家），95% 區間以按玩家重抽的 bootstrap 計算。「與測試相同的題目大小組成」（EQ）只算 5／10／15／20 局的題、各大小等權。辨識器與模擬題只用讓子 ≤ 1 的棋。已知的未修正誤差：讓先局也以貼目 7.5 分析，約 1.5% 的棋局勝負被判反，只影響勝率與目數特徵，訓練與測試設定相同。

**測試資料的使用與匿名性。** 沒有任何模型以測試棋局訓練：沒有偽標籤，也沒有以測試資料估計的先驗或參數進入任何模型。除了推論，測試棋局（不含標籤）只用於不改變模型與答案的檢查：(1) 與訓練棋局的重複比對、訓練與測試特徵分布的對抗驗證；(2) 新模型在測試棋局上的無標籤行為檢查（與留出折比對，用來抓洩漏）；(3) 建置流程的把關：新辨識器在測試棋局上新增的確信辨識，至少要是訓練棋局上新增量的 0.67 倍，否則停止建置，每個版本都通過；(4) 交付前與前一版的差異統計；(5) 把驗證增益換算成測試期望值；(6) 以 EM 估計測試的類別比例（診斷用，與公開榜結果矛盾，未採用）。這些檢查只用來找出洩漏與程式錯誤，不用來在正常的候選之間挑選。官方說明寫明棋譜已匿名化、不得用於識別真實使用者；對手辨識只把匿名棋局連到官方提供的匿名 player_id，用途是讀取該代號在訓練集的段位標籤（由著手判斷棋局屬於哪個 player_id 也正是同一份訓練集上競賽一的官方題目）。我們沒有使用外部帳號或網路資料，沒有嘗試把任何代號對應到真實使用者。開發期間另以不用標籤的方式檢查過測試資料的結構（測試玩家是否在訓練名單內、兩題是否為同一位玩家、測試玩家的其他棋局是否以匿名對手身分出現在訓練集），都沒有找到連結，也沒有用在任何模型或答案上。結果全部由程式產生，沒有人工修改或標註。

## 伍、訓練方式

除 CNN 外，所有模型都以交叉擬合訓練，第二層模型只在第一層的折外輸出上訓練，讓訓練與測試的輸入同分布。單局模型、對手身分通道與題目模型按玩家分 5 折（StratifiedGroupKFold，random_state 0）；身分辨識器、中盤樸素貝氏與融合參數按棋局分 5 折，任何一盤棋只由沒看過它的模型評分。CNN 只以 85% 的玩家訓練一次。

| 模型 | 訓練資料 | 主要設定 |
|------|--------|--------------------|
| CNN | 官方訓練集局面 | AdamW 5e-4、cosine 排程、EMA 0.9995、30 輪 × 2,000 步；同一玩家 1–4 局 × 每局 12 手的 logits 先平均再算損失 |
| 單局 LightGBM | 已分析的 55,706–254,871 局 | 學習率 0.03、31 葉，以訓練折內 12% 的玩家早停 |
| 開局網路 t2、t5 | 963,579 局 | AdamW 1e-3、OneCycle（Smith & Topin, 2019）、批次 2,048、40 輪 |
| 中盤網路 m1 | 同上 | 批次 1,024、60 輪 |
| 全局網路 m2 | 同上 | 四個 40 輪的 OneCycle 週期（共 160 輪） |
| 融合參數 | 每折留出 10,000 個記錄者一方 | 11 個參數，L-BFGS 最大化對數概似 |
| 對手身分通道 | 963,579 局 | LightGBM，每折 3 個種子平均 |
| 題目模型 | 由折外輸出抽出的模擬題 | GBM 5 個種子；Transformer 2,000 步、批次 512、AdamW 1e-3、5 個種子 |

辨識網路的訓練有兩個重點。第一，每一步都隨機取手、隨機取盤面對稱，等於很強的資料增強，20 輪時遠未收斂；把 m1 由 20 輪加到 60 輪、m2 加到 40 輪後，m2 單獨的辨識率由 42% 升到 49%。第二，m2 以學習率週期重啟（Loshchilov & Hutter, 2017）延長訓練：由前一個週期同一折的權重起跑，學習率由 4e-5 升到 1e-3 再以餘弦降到 0，共四個週期，單獨辨識率升到 55%。融合參數在每一折留出的棋局上擬合，另取 10,000 個記錄者一方報告辨識率。

題目模型以模擬題訓練：Transformer 每 100 步以 15% 的玩家評估並保留最好的權重；驗證時按玩家 5 折，正式模型用全部玩家。每項改動在執行前寫下採用條件，新舊版本在同一批模擬題上配對比較（後期條件為分數差 > 0 且 log-loss 改善）。測試棋譜做兩次隨機對稱抽取，D2、D1、C3 三組平均兩次抽取的預測，以降低抽取的雜訊。我們的程式都固定隨機種子；身分辨識器的訓練合計約 80–90 GPU 小時，KataGo 分析約 45 小時，最後的建置流程約 4 小時。

## 陸、分析與結論

**各部分的貢獻。** 圖 2 是驗證分數隨各部分加入的變化。只看棋的內容為 0.739；加入對手身分通道的第一版升到 0.779，再加入更多辨識器到 0.806，最後版本為 0.8267，合計 +0.088。公開榜的歷程方向一致：只看棋的內容 0.7502，最後版本 0.8427；其中最後一步在公開榜上的 +0.0095 只來自 12 題的變動，應視為抽樣誤差，不是 R9 的證據。私有榜為 0.8238（第 1 名）；以與測試相同的題目大小組成，最後版本的驗證估計是 0.834，400 題分數的標準誤約 0.015，公開與私有兩榜的平均 0.8332 與它相近。

![圖 2　各部分加入後的驗證分數（45,972 道模擬題；橫軸由 0.70 起）。](figures/fig2_contrib.png){width=15cm}

最後三步是把辨識網路訓練得更久。R6（m1、m2 訓練加長）+0.008；R7（m2 再一個週期）+0.002；第三個週期只改善 log-loss、分數沒有增加，沒有採用；第四個週期（R9）在與測試相同的題目大小組成（EQ）上的分數差 +0.0006（95% 區間 [−0.0013, +0.0028]），log-loss 改善，依事前規則採用為最後版本；但它是對同一基準的第二次嘗試，審查估計分數差 ≤ 0 的機率約 0.29，所以分數增益應視為零。（以上增量 R6、R7 為全部題目的平均。）加大網路（512 維 × 8 層）則過擬合。

**認出的對手愈多，分數愈高。** 圖 3 依題目內有把握認出對手的局數分組。認不出對手的題目（佔 0.8%）只提升 0.021；認出 8 局以上的題目，分數由 0.771 升到 0.864。（「不用通道」為題目 GBM 與集合模型各半、不含多任務模型族的混合。）辨識率受對手在訓練集裡的棋局數限制：少於 50 局的玩家只認得出約 24%，400 局以上約 80%。

![圖 3　依題目內認出對手的局數分組的驗證分數。](figures/fig3_identified.png){width=15cm}

**錯誤分析。** 圖 4 是最後版本的混淆矩陣。完全答對 73.8%、差一級 24.0%、差兩級以上 2.1%，剩下的誤差幾乎都是相鄰兩級的混淆。各級分數（含差一級的 e⁻¹ 分）兩端最高（D 0.907、6D 0.920），1D 最低（0.630，完全答對只有 42%）：1D 有 36% 被答成 A，因為訓練玩家中 A 佔 19.8%、1D 只佔 5.4%，兩級又相鄰。模型的機率是校準的（各級平均機率與實際比例最多差 0.007），最大機率超過 0.9 的題目有 96% 完全答對。

![圖 4　最後版本的混淆矩陣（每列為一個真實段位，數字為百分比）。](figures/fig4_confusion.png){width=11cm}

**成功與失敗的例子。** 下表是四道 10 局的模擬題，依固定規則由第一個評估挑出，不是人工挑選：每一類依固定條件篩選後取第一題（例 2 依認出局數排序，其餘依最大機率排序）。「認出的對手的段位」是後驗大於 0.5 的那些局中，被認出的訓練玩家的段位標籤。

表 1　成功與失敗的例子

| 例子 | 真實段位 | 不用通道 | 使用通道（最大機率） | 認出對手的局數 | 認出的對手的段位 |
|------|------|------|--------|------|------------|
| 1 成功 | D | C | D（0.97） | 8/10 | D×7、C×1 |
| 2 成功 | 1D | 3D | 1D（0.52） | 9/10 | A×4、1D×3、2D×1、4D×1 |
| 3 失敗 | 4D | 5D | 5D（0.74） | 1/10 | 4D×1 |
| 4 失敗 | 5D | 6D | 6D（0.98） | 7/10 | 5D×3、6D×4 |

例 1 只看棋的內容答 C，但認出的 8 位對手有 7 位是 D，通道把答案拉回 D。例 2 只看棋的內容高估了兩級；對手集中在 A 與 1D，通道把答案改成 1D，但把握只有 0.52，反映 A／1D 之間的混淆。例 3 只認出 1 局，通道沒有足夠的證據，答案維持棋的內容的判斷，差一級。例 4 認出 7 局，但這位 5D 玩家較常和 6D 對手下棋，通道以很高的把握把答案推高一級；這說明「對手段位接近本人段位」只是統計上的傾向，常和較強或較弱對手下棋的玩家會被系統性地高估或低估。

**有效與無效的嘗試。** 有效的是：人類棋風模型的多段位似然、去先驗再聚合、對手側的獨立證據、題目層級的學習式聚合、對手身分通道，以及在相近的訓練量下組合看法不同的辨識器（第二個開局網路單獨沒有增益，與第一個平均則有）。量過但沒有增益的是：更大的 CNN、人類棋風模型的微調、原始手順的序列 Transformer、單局 MLP、同色題訓練、偽標籤（只在訓練玩家上模擬）、以 EM 估計類別先驗（在模擬題上評估）、溫度校正、第三與第四個中盤網路，以及外部強度估計模型 SE∞（Chen et al., 2025）的輸出。

**驗證上的教訓。** 第一，KataGo 隨機對稱的逐手輸出帶有快取指紋：同一段抽取時間內反覆出現的局面得到完全相同的數值，而訓練棋局是按段位分批抽取的，逐手序列模型因此讀出段位，產生一次假突破；之後每個新模型都先在測試棋局上做無標籤的行為檢查。第二，公開榜 400 題的標準誤約 0.015，不足以分辨小改動。11 月 15 日以前，公開榜影響過兩件事：解碼先驗的兩組成對上傳都支持訓練分布先驗；11 月 7 日至 12 日的五個小改動版本公開分數都低於當時的基礎版本，我們因此退回該版本；其中三項之後在驗證上重測（多任務集合模型重新採用），自蒸餾沒有再測，它沒有被採用部分是因為公開榜。之後的取捨都由事前寫定規則的驗證決定，公開分數只作一致性檢查；唯一的例外是 11 月 15 日事先寫下的保護條件「新版公開分數低於 0.744 就退回前一版」，沒有觸發。整個比賽共上傳 24 次。第三，驗證必須使用與測試相同的題目大小組成，否則對題目大小敏感的參數會選錯。

**限制。** 測試棋局的對手約 83–87% 在訓練名單內（訓練棋局約 94%），測試上有把握的辨識比例約為訓練的 0.85–0.9 倍。CNN 沒有交叉擬合，估計讓驗證分數偏樂觀約 0.002–0.005（新舊版本的配對比較不受影響）。驗證中辨識網路看過「對手名下、對上本人的其他對局」，測試玩家則不在訓練檔裡；約 1% 的有把握辨識依賴這條路徑（在兩個開局網路加樸素貝氏時量測），對分數的影響小於 0.001。

**結論與未來方向。** 只看棋的內容，這個任務的上限估計約 0.76：同一位玩家的著手相對於他的段位有約 0.75–1 級的固定偏差，局數再多也平均不掉。把「對手是誰」當作第二條證據線後，驗證分數由 0.739 升到 0.827，私有榜 0.8238。可能的改進方向：(1) 改善棋局少的玩家的辨識，例如以少樣本學習或從對局網路傳遞身分資訊；(2) 把對局網路（誰和誰下過棋）建成圖，以圖神經網路一起推論多位玩家的段位；(3) A 與 1D 的混淆來自先驗與鄰級結構，機率本身已校準，需要能區分這兩級的新證據，例如終局階段的官子品質或時間使用等目前沒有用到的資訊。

## 柒、程式碼

Github 連結：https://github.com/joshua12390902/aicup2026-go

repo 包含資料處理、KataGo 特徵抽取、各模型的訓練與預測、驗證與建置腳本：src/ 是基礎管線（SGF 解析與讓子修正、KataGo 特徵、CNN、單局與題目模型、測試預測），experiments/ 是身分辨識器、對手身分通道、驗證與最後版本的建置腳本。README.md 說明安裝與環境設定、目錄結構與重要模塊的輸入輸出；docs/REPRODUCE.md 是由官方資料從頭重現的步驟與每一步的等待條件；docs/RUNBOOK.md 列出每支程式的指令與參數；requirements.txt 列出套件版本；scripts/setup_katago.sh 下載 KataGo 引擎與兩個網路。

最後的提交檔由 experiments/chain_r9.sh 與 experiments/chain_mt_build.sh 產生；scripts/verify_final_submission.py 由 48 個題目模型的預測檔重組答案並與上傳檔逐題比對。我們在一個只放了公開 repo 內容與這些預測檔的全新目錄中執行，800 題全部與上傳檔相同。這 48 個預測檔（約 5 MB）由測試資料導出，放在下述私有 repo，主辦單位需要時可提供。

訓練權重、特徵與預測檔（約 78 GB）由競賽資料導出，依資料條款只供本競賽使用，所以不放在公開 repo，而存放在私有的 Hugging Face repo（penyi/aicup2026-go-artifacts），附還原步驟與 KataGo 的兩份授權全文；主辦單位需要時可提供存取權限。從頭重跑時，KataGo 隨機對稱的抽取與 GPU 上的訓練不保證逐位元相同，答案會非常接近但不一定逐題相同。

## 捌、使用的外部資源與參考文獻

**外部資源。**

- KataGo 引擎 v1.18.2（MIT 授權）：https://github.com/lightvector/KataGo/releases 。逐手分析，每手 1 次訪問、不搜尋。
- KataGo 主網路 kata1-b18c384nbt-s9996604416-d4316597426（KataGo Neural Network License）：https://media.katagotraining.org/uploaded/networks/models/kata1/ 。只做推論。
- KataGo 人類棋風模型 b18c384nbt-humanv0（KataGo Neural Network License）：https://github.com/lightvector/KataGo/releases/tag/v1.15.0 。只做推論，取 11 個段位設定的似然。
- 人類棋風模型的 PyTorch 檢查點 b18c384nbt-humanv0.ckpt（KataGo Neural Network License）：https://media.katagotraining.org/uploaded/networks/models_extra/ 。實驗：凍結主幹探測與以官方訓練集微調；沒有增益，未採用。
- SE∞ 強度估計模型 se_go.pt、se_infty_go.pt（GPL-3.0；Chen et al., 2025）：https://rlg.iis.sinica.edu.tw/papers/strength-estimator 。實驗：輸出作為特徵；未採用，程式碼不含其檔案。
- KataGo 原始碼中的 Python 程式（GitHub master 分支 commit d91ea85，MIT 授權）：https://github.com/lightvector/KataGo 。只用於上列檢查點的實驗（src/hsl.py）。
- 官方教學程式 commit 359e06f：https://github.com/AILAB-NDHU/AICup-2026-Tutorial 。只參考提交格式。
- 官方資料集 v1.1：https://github.com/AILAB-NDHU/aicup2026-go-dataset 。唯一的訓練資料。
- 程式庫 PyTorch、LightGBM、NumPy、pandas、SciPy、scikit-learn、numba、matplotlib（版本見壹；BSD、MIT 等授權）：https://pypi.org 。
- pandoc 3.1.3（GPL-2.0+）：https://pandoc.org 。只用於產生本報告的 Word 檔。

KataGo 的兩份授權全文附在程式碼的 licenses/。外部資源對分數的貢獻：早期的一次題目層級消融（每人 4 局，約 1,200 道驗證題）中，只用自行訓練的 CNN 得 0.509，只用 KataGo 特徵得 0.603，兩者合用 0.626；單局層級只用本人著手時，人類棋風模型的特徵即達 0.354，全部特徵為 0.355。對手身分通道（0.739 → 0.827）只用官方訓練集的 player_id 與棋譜，沒有使用任何外部資源。

**生成式 AI 的使用。** 整個參賽過程（2026 年 10 月 29 日至 11 月 25 日）與撰寫本報告時使用 Anthropic 的 AI 程式助理 Claude Code（https://www.anthropic.com/claude-code ），主對話的模型為 Claude Fable 5.1、Fable 5.2，11 月 25 日起為 Claude Opus 5.5；研究與審查也使用子代理（11 月 7 日起為 Claude Opus 系列）。沒有使用其他生成式 AI 工具。做法與貢獻如下：

- 程式：repo 的程式碼（資料處理、KataGo 特徵抽取、各個模型、驗證、建置腳本、架構圖）大部分由它在參賽者的指示下撰寫與修改。
- 實驗：它執行訓練與評估、整理結果，並依事前寫下的採用規則提出是否採用的建議；每個候選檔交付前的獨立審查，也由另開的 AI 代理在唯讀模式下完成。
- 文件：實驗紀錄與本報告的初稿由它撰寫，經參賽者審閱。
- 方法由參賽者提出的部分（實作都由 AI 工具完成）：(1) 辨認對手，從著手認出每盤棋的對手是哪一位訓練玩家，再把該對手的段位當成本人段位的證據；五個辨識器的設計與實作由 AI 工具完成；(2) 以棋風辨識玩家的多任務架構（對比學習分支與高斯迴歸分支），即多任務集合式 Transformer；(3) 以學習率週期重啟延長辨識網路的訓練；(4) 以驗證集而不是公開榜分數做取捨，並在交付前派獨立的審查代理找缺陷；(5) 嘗試 Transformer 架構；(6) 合併多種模型，以及把文獻調查擴到圍棋以外的領域；(7) 採用準則「預期增益為正即採用」。
- 方法由 AI 工具提出的部分：段位輪廓與角色輪廓、雙重交叉擬合與兩項洩漏檢查、驗證流程，都經參賽者同意後實作。
- 參賽者負責：設定目標與方向、規則上的取捨（不使用外部棋譜與競賽一的資料、不以測試資料訓練）、批准耗時的運算、決定上傳的檔案，並對最後結果負責。

AI 工具不是模型的一部分：它沒有提供任何資料，也沒有直接產生或修改任何答案。AI 工具做文獻與賽事調查時讀過公開的論文、官方頁面與公開的 GitHub repo（包括其他參賽者公開的 repo），沒有使用其中的程式、特徵或預測。本隊為單人隊伍，比賽期間程式碼 repo 為私有，沒有與其他隊伍交換程式、特徵或預測。

**參考文獻。**

::: {custom-style="Reference"}
Chen, C.-J., Shih, C.-C., & Wu, T.-R. (2025). Strength estimation and human-like strength adjustment in games. In *Proceedings of the Thirteenth International Conference on Learning Representations (ICLR 2025)*. https://arxiv.org/abs/2502.17109

Elkan, C. (2001). The foundations of cost-sensitive learning. In *Proceedings of the 17th International Joint Conference on Artificial Intelligence* (Vol. 2, pp. 973–978).

Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-excitation networks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 7132–7141). https://doi.org/10.1109/CVPR.2018.00745

Ilse, M., Tomczak, J. M., & Welling, M. (2018). Attention-based deep multiple instance learning. In *Proceedings of the 35th International Conference on Machine Learning* (Vol. 80, pp. 2127–2136). PMLR.

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems* (Vol. 30, pp. 3146–3154). Curran Associates.

Khosla, P., Teterwak, P., Wang, C., Sarna, A., Tian, Y., Isola, P., Maschinot, A., Liu, C., & Krishnan, D. (2020). Supervised contrastive learning. In *Advances in Neural Information Processing Systems* (Vol. 33, pp. 18661–18673). Curran Associates.

Kuboki, K., Ogawa, T., Hsueh, C.-H., Yen, S.-J., & Ikeda, K. (2025). Policies of multiple skill levels for better strength estimation in games. In *Proceedings of the AAAI Conference on Artificial Intelligence and Interactive Digital Entertainment (AIIDE 2025)*. https://arxiv.org/abs/2505.00279

Lee, J., Lee, Y., Kim, J., Kosiorek, A. R., Choi, S., & Teh, Y. W. (2019). Set transformer: A framework for attention-based permutation-invariant neural networks. In *Proceedings of the 36th International Conference on Machine Learning* (Vol. 97, pp. 3744–3753). PMLR.

Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. In *Proceedings of the 5th International Conference on Learning Representations (ICLR 2017)*.

Nix, D. A., & Weigend, A. S. (1994). Estimating the mean and variance of the target probability distribution. In *Proceedings of the 1994 IEEE International Conference on Neural Networks* (Vol. 1, pp. 55–60). https://doi.org/10.1109/ICNN.1994.374138

Saerens, M., Latinne, P., & Decaestecker, C. (2002). Adjusting the outputs of a classifier to new a priori probabilities: A simple procedure. *Neural Computation, 14*(1), 21–41. https://doi.org/10.1162/089976602753284446

Smith, L. N., & Topin, N. (2019). Super-convergence: Very fast training of neural networks using large learning rates. In *Proceedings of SPIE 11006, Artificial Intelligence and Machine Learning for Multi-Domain Operations Applications* (Article 1100612). https://doi.org/10.1117/12.2520589

Wang, H., Wang, Y., Zhou, Z., Ji, X., Gong, D., Zhou, J., Li, Z., & Liu, W. (2018). CosFace: Large margin cosine loss for deep face recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 5265–5274). https://doi.org/10.1109/CVPR.2018.00552

Wu, D. J. (2019). *Accelerating self-play learning in Go* (arXiv:1902.10565). arXiv. https://arxiv.org/abs/1902.10565
:::
