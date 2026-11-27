# `experiments/` 索引

這個資料夾是平的（腳本之間以相對於 repo 根目錄的路徑互相呼叫，所以不搬動檔案；它們讀寫的測試預測檔在 repo 根目錄，11/25 之後已移到不進 git 的 `outputs/predictions/`，見 `docs/RUNBOOK.md`「資料夾」）。下面先列**目前版本（`submission_d1qr5.csv`，R9）實際用到的腳本**，再列較早版本（R3–R5）的建置腳本與診斷資料夾，最後是其餘全部腳本（歷次實驗；多數已結案，結果在 `research/experiment_log.csv` 與 `REPORT.md` §4）。`research/experiment_log.csv`、`REPORT.md` 以及說明中引用的 `PLAN.md` 與 `research/` 都是開發紀錄，不在公開 repo 內。
說明欄是各檔開頭的註解／docstring 的第一段（自動擷取，英文原文；超過 230 個字元時在字的邊界截斷，以「…」表示；檔頭沒有說明的另以中文註明）。基礎管線在 `src/`，指令在 `docs/RUNBOOK.md`。

## 目前版本用到的腳本

### 辨識網路與融合

| 檔案 | 說明 |
|---|---|
| `idnet2.py` | 訓練開局網路 t2（目前版本）。E29 (2026-11-15): player-identity network - which labelled training player is the anonymous OPPONENT of a game? Input: the first L plies of a game (absolute coordinates) with a marker on the moves of the side to identify and that … |
| `idnet3.py` | E29 (2026-11-15), v3 of the player-identity network (see experiments/idnet_lib.py; v1 idnet.py, v2 idnet2.py). Which labelled training player is the anonymous OPPONENT of a game? Trained on the TARGET sides of the training games … |
| `idnet_lib.py` | E29: shared parts of the player-identity networks (experiments/idnet3.py, experiments/idnet_feats.py). Input of the network: the first L plies of a game (absolute coordinates), a marker on the moves of the side to identify and … |
| `idnet_feats.py` | E29: opponent-identity features from saved identity networks (weights data_proc/exp/idnet/<TAG>_fold<k>.pt of experiments/idnet.py / idnet2.py / idnet3.py), without the EM player prior of idnet2.py (2026-11-15: on the same games … |
| `nbmid_feats.py` | E35 (2026-11-15, design panel "boardaware" stage 0): board-aware features of every move in plies 41-240 (0-based 40..239), for the middle-game naive-Bayes player model that is fused onto the opening identity networks … |
| `idnet_nbfuse.py` | E35 (2026-11-15): opponent-identity features from the opening identity networks FUSED with a middle-game naive-Bayes player model. The identity networks (experiments/idnet3.py) read only the first 40 plies; this adds the evidence … |
| `midnet_lib.py` | E35b (2026-11-15): shared parts of the MIDDLE-GAME identity network (experiments/midnet.py; fused with the opening networks by experiments/idnet_nbfuse.py MID=<TAG>). The opening networks (idnet3.py) read the first 40 plies as … |
| `midnet.py` | E35b (2026-11-15): training of the MIDDLE-GAME identity network (experiments/midnet_lib.py). Which labelled training player made the moves of one side in plies 41-240? Trained on the TARGET sides (the player a game is stored … |
| `midnet2_lib.py` | E35c (2026-11-15 night): second version of the board-aware identity network (first version: midnet_lib.py / midnet.py, tag m1, plies 41-240, factor features from experiments/nbmid_feats.py). The first pilot showed (PLAN 23:30) … |
| `midnet2.py` | E35c (2026-11-15 night): training of the second board-aware identity network (experiments/midnet2_lib.py). Target sides of the games outside a GAME fold (the folds of idnet_lib.load_games), player ids only. Each step: MD_BS sides … |

### 對手身分通道與 harness

| 檔案 | 說明 |
|---|---|
| `oid_stack.py` | E29: first-level 'opponent identity' channel. Per game: who is the anonymous opponent (experiments/idnet.py: class posterior of the identified labelled player, the largest player posterior, entropy) + handicap + colour -> LightGBM … |
| `qset_big.py` | High-powered check of the set model against / with the question GBM: evaluation questions from ALL 8,007 players (every player has 20 analysed games after round C; the questions of blend_cv.py only cover the 1,137 players with >= … |
| `oid_cmp.py` | E29: paired comparison of two versions of the opponent-identity channel (two XTAGs of experiments/qset_big.py XCH= runs) on the same single-colour questions, pooled over the evaluations (joint bootstrap over players). Forms: GBM … |
| `chain_oid_h.sh` | E29: harness stage for a new identity network (general version of chain_oid_t2h.sh; review 2026-11-15: the XTAG is derived from the channel tag and the script refuses to start if caches or channel dirs of that tag already exist … |
| `chain_oid_h2.sh` | Harness arm for an EXISTING identity feature file and an explicit channel tag (2026-11-16; chain_oid_h.sh derives both from a network tag and builds one arm). Several arms - channel options of experiments/oid_stack.py - can share … |

### 正式建置、混合、交付前體檢、上傳後的一致性檢查

| 檔案 | 說明 |
|---|---|
| `chain_r6.sh` | R6 chain (2026-11-18; PLAN 18:06). Run as: bash runs/chain_r6.sh > runs/chain_r6.out 2>&1 (a COPY under runs/ is executed) Identity networks retrained longer: m2L (m2, 40 epochs) and m1L (m1, 60 epochs) replace m2 and m1 … |
| `chain_r7.sh` | R7 chain (2026-11-20; PLAN 09:xx). Run as: bash runs/chain_r7.sh > runs/chain_r7.out 2>&1 (a COPY under runs/ is executed) The identity network m2 with a second learning-rate cycle: m2W (m2L weights + one more 40-epoch OneCycle … |
| `chain_r8.sh` | R8 chain (2026-11-20; PLAN 16:01). Run as: bash runs/chain_r8.sh > runs/chain_r8.out 2>&1 (a COPY under runs/ is executed) The identity network m2 with a THIRD learning-rate cycle: m2X (m2W weights + one more 40-epoch OneCycle … |
| `chain_r9.sh` | R9 chain (2026-11-21; PLAN 01:39). Run as: bash runs/chain_r9.sh > runs/chain_r9.out 2>&1 (a COPY under runs/ is executed) The identity network m2 with a FOURTH learning-rate cycle: m2Y (m2X weights + one more 40-epoch OneCycle … |
| `chain_oid_sub.sh` | E29 production build (2026-11-15): question GBMs and set models WITH the opponent-identity channel (experiments/idnet.py -> experiments/oid_stack.py -> pseudo first-level runs runs/cv_AB<GROUP>oid<OIDTAG><K> with oof.npz … |
| `chain_oid_sub_d2.sh` | E33 (2026-11-15): the D2 group (40 analysed games per player) WITH the opponent-identity channel, for the blend "production weights + D2:1" (validated on a second question seed: experiments/blend_xch_cmp.py 1 D2). Question GBMs … |
| `chain_mt_build.sh` | Parameterised copy of experiments/chain_mt_final.sh (the R5 build; 2026-11-18 for R6): the multi-task set family (fit_qset.py --mt, the harness recipe QLOSS=mt0 MT_DROP=0) WITH the channel <OIDTAG> for every pipeline of the blend … |
| `make_blend_info.py` | Candidate submissions from the question models with the info features of E25 (2026-11-11; experiments/chain_info_sub.sh, chain_info_d2.sh, chain_info_sd.sh). python experiments/make_blend_info.py [OUT=submission_d1qi.csv] … |
| `make_blend_w3.py` | Final blend with three families (2026-11-17, R5): GBM, set, multi-task set; inside each family the 1..n and the 5/10/15/20 version are averaged. python -I experiments/make_blend_w3.py OUT GROUPS GBM SET MT W_GBM W_SET W_MT e.g. … |
| `precheck_oid.py` | E29: label-free checks of a candidate built with the opponent-identity channel before it is handed over (lesson of 2026-11-12: a new family whose test posteriors look different from the old ones is a bug until proven otherwise). … |
| `lb_consistency3.py` | Public-board consistency check for the E29 candidates (2026-11-15), in the spirit of lb_consistency2.py: AGGREGATE statistics only - no answer is changed or chosen with them. How many public answers does a candidate change against … |

建置鏈另外呼叫下列在後面小節的腳本，它們的列都標為「最後版本使用」：`mt_framework.py`（harness 的多任務臂）、`diag_1115/pair_memory4.py` 與 `diag_1116/oid_transfer_len.py`（兩條紅線）、`diag_1116/oid_cmp_hd.py`（`chain_oid_h2.sh` 依題目讓先比例分層的比較）、`diag_1118/r5form_cmp.py`（採用規則的配對比較）。

## 較早版本的建置與 harness 臂（R3–R5，11/16–11/18）

最後版本不執行這些腳本；其中 `chain_h2_r3.sh` 產生的融合 `oid_t25nbm12.npz` 與 harness 臂 `oid_m12r` 是 `chain_r6.sh` 的把關基準（`docs/REPRODUCE.md` 第 6 節）。

| 檔案 | 說明 |
|---|---|
| `chain_h2_r3.sh` | H2 + R3 chain (2026-11-16). Run as: bash <this file> > runs/chain_h2_r3.out 2>&1 (a COPY under runs/ is executed, so this draft can still be edited) 1. wait for the last m2 fold; 5-fold fusion t25 + NBact + m1 + m2 with 4 board … |
| `pilot_watch.sh` | fold-0 evaluation of the two diversity pilots (m1b, m3) as soon as the afternoon chain reports them: fusion with MID_TTA=4, pair memory (single fold), yardstick. |
| `chain_mt_final.sh` | R5 build (2026-11-17; PLAN 18:31): the multi-task set family (fit_qset.py --mt, the harness recipe QLOSS=mt0 MT_DROP=0) WITH the m12r channel for every pipeline of the R3 blend (D2, D1, C3, C1, F x 5), prefixes qsetUM (sizes 1..n) … |
| `make_blend_w.py` | Final blend with explicit family / size-version weights (2026-11-17; the knob found by experiments/diag_1117/postproc_knobs.py). python -I experiments/make_blend_w.py OUT GROUPS GBM SET W_SET W_N [REF] e.g. python -I … |
| `chain_final_arms.sh` | Final harness arms (2026-11-17; PLAN 18:03): arm I = info features (PAR=1 H1S=1) on the m12r channel (XTAG oid_m12rpq); arm M = multi-task set family (QLOSS=mt0 MT_DROP=0) on the m12r channel (GBM caches copied from the m12r arm … |
| `chain_gbm_hp.sh` | Question-GBM hyper-parameter arms on the m12r channel (2026-11-18; PLAN 11:55). The set caches are copied from the m12r arm, so only the GBMs are trained (CPU). bash runs/chain_gbm_hp.sh "D2 0 0" G1:num_leaves=7 … |

## 診斷資料夾（都不使用測試標籤）

### `diag_1111/`

| 檔案 | 說明 |
|---|---|
| `README.md` | Diagnostics of 2026-11-11 (evening): noise decomposition (E23), gate experiments (G1, G2), handicap-1 direction |
| `autocorr.py` | Label = mode of the player's single-game ranks (organisers' README). If the rank at game time varies slowly and the file order is chronological, the opponent-side evidence (a different opponent every game, same rank as the player … |
| `ctx2.py` | Game-context normalisation probe. In one game the target-only and the opponent-only evidence move together (within-player cov 1.16 class^2): a shared game-level component c_g. Target for a label-free model: s_g = mean of the two … |
| `ctx_probe.py` | Can the game-level part of the evidence noise be predicted from the game's own context? Target: within-player residual of the scalar evidence, r_g = x_g - mean of the same player's OTHER games (label-free given player grouping). … |
| `drift.py` | (1) Is there a trend of the evidence along a player's game order (file order = key)? (2) within-player, between-game correlation of the target-side and opponent-side scalar evidence (shared game-time rank or shared game context). … |
| `harness_q.py` | Rebuild the evaluation questions of experiments/qset_big.py 0 0 e C3 (verified against the cached qy/qp/qn) and return per-question game rows. |
| `hd1dir.py` | Do the per-game stackers already handle the direction of handicap-1 games (they see hd1 and color)? Mean of (label - evidence scalar) by HD x colour, for the opponent-only stacker and the full stacker; and the same at question … |
| `len_var.py` | Within-player variance of unshrunk per-game strength statistics versus game length (target moves m): Var = a + b/m ? a = game-level variance (does not shrink with more moves), b/m = move-sampling variance. |
| `plda_gate.py` | Gate for the 'speaker-recognition back-end' line (speech agent P2): size-aware Gaussian discriminant on the question mean of ALL raw per-game features, with covariance B + W/n (B = between players within a class, W = between games … |
| `resid_screen.py` | Psychometrics agent P1: can ANY raw per-game feature (question mean / SD, both sides, no pre-filtering -> suppressors allowed) predict the residual of the current blend (label - posterior mean)? Gate: out-of-fold R^2 >= 0.03 at n … |
| `shared.py` | Within-player, between-game co-variation of the TARGET-ONLY evidence and the OPPONENT-ONLY evidence (two stackers with disjoint inputs). A shared game-level component = either the rank at game time varies across a player's games … |
| `shared2.py` | Is the shared game-level component (target-only vs opponent-only evidence moving together within a player) real or a shrinkage artefact? (a) by class of the player; (b) with raw, unshrunk statistics (human-SL MLE rank of each … |
| `stk_var.py` | Variance components of the per-game evidence of the production stackers, in class units. Scalar evidence: cross-fitted ridge of the class index on the per-game evidence vector, rescaled so that the player mean has slope 1 on the … |
| `strat.py` | Where does the offline gain of the mt0 family come from? Paired differences of the three scored blend forms by stratum (win record of the question) and size. |

### `diag_1115/`

| 檔案 | 說明 |
|---|---|
| `acc_by_games.py` | E29: identification accuracy on unseen target sides by the number of training games of the player (data scaling), by colour and by handicap. Identity network of fold 0. |
| `chan_transfer.py` | Label-free transfer check of a fitted opponent-identity CHANNEL (the output of experiments/oid_stack.py, not the identity network): how sharp is the channel's class posterior on the TEST games compared with the training games … |
| `chan_value.py` | E29: value of the opponent-identity channel per game as a function of the identity network (same games: game fold 0; LightGBM own-label model cross-fitted over the player folds, as experiments/oid_stack.py). python chan_value.py … |
| `chan_value_cond.py` | E29 (design review 2026-11-15): per-game value of the opponent-identity features CONDITIONAL on what the question models already have - the out-of-fold posteriors of the KataGo stackers on the own side (runs/cv_ABD2d0_v5) and on … |
| `chan_value_cond3.py` | E35 (2026-11-15; copy of chan_value_cond.py with the fixes asked by the design judges): per-game value of opponent-identity features CONDITIONAL on what the question models already have (out-of-fold posteriors of the KataGo … |
| `closure.py` | How often is the anonymous opponent one of the 8,007 labelled players? Confidence (largest player posterior) of the identity network on unseen games: f_in = target sides (the player IS in the candidate set), f_out = target sides … |
| `colour_recon.py` | Report correction 2026-11-15 (workflow angle "rank-ladder"): how much of a colour-class relation can be reconstructed from the training set? Rated even games on Yugen no Ma choose colours by nigiri; the organisers sampled every … |
| `excess.py` | E29 step 4: a model-free test for hidden games of a player on the OPPONENT side of training games. Signature = the player's most frequent tuple of first-k own moves (absolute coordinates) in the question's colour, used in at least … |
| `feat_design.py` | E29: which summary of the identity posterior should the channel see? Opponent sides of the game-fold-0 games, identity network <TAG>_fold0; the own-label LightGBM is cross-fitted over the player folds (as … |
| `fusion_gap.py` | Where does the harness -> test gap of the self-estimated channel gain come from: the INPUTS (the channel evidence and its relation to the no-channel posterior) or the trained question models? The same model-free statistic on both … |
| `gain_by_conf.py` | E29: harness gain of the opponent-identity channel by how many opponents of a question were identified confidently (D2 single-colour evaluation, seed 0, pipeline 0). The evaluation questions are regenerated with the harness's … |
| `gap_strata.py` | Where is the harness -> test gap of the self-estimated channel gain (experiments/diag_1115/selfest_gain.py, selfest_pernet.py: 0.81 like for like)? Per question: the margin of the with-channel answer over the no-channel answer … |
| `gap_strata2.py` | Follow-up of gap_strata.py: in the stratum 'opponents identified at > 0.9', which INPUT differs between harness and test questions - the no-channel posterior, the channel-only posterior (sum of the per-game channel evidence) or … |
| `hidden_games.py` | E29 check 3: are other games of the TEST players stored in the training files, with the test player as the anonymous opponent? Network: data_proc/exp/idnet/heldout10_fold0.pt (own_side2.py; never saw the players with id % 10 == 0 … |
| `ident1.py` | E29 step 5: single-game identification of a player among all 8,007 labelled players (the 'who is the opponent?' direction). Every player gets an opening model per colour (first J own moves, naive Bayes, from all their stored games … |
| `idlink.py` | E29 step 1-2 (training data only). 1. How much identity information does ONE game carry? A player's opening model (first J own moves, absolute coordinates, naive Bayes) from 20 of their games of one colour scores their OTHER games … |
| `lookalike.py` | E29 check 2b: for players the identity network has NEVER seen (id % 10 == 0; network heldout10_fold0), does the label of the training player they are identified as (the "lookalike") say anything about their own label, by … |
| `ncm_knn.py` | E29: can the identity network's EMBEDDINGS identify players better than its learned class weights, especially players with few games? Fold-0 network <TAG>: embeddings of the training-fold target sides (gallery) and of the held-out … |
| `oid_channel.py` | E29 / L2: opponent-identity channel. For every game: who is the anonymous OPPONENT? Posterior over the labelled training players from their opening models (first J own moves of the opponent's colour, naive Bayes; prior … |
| `own_side.py` | E29 check: is the test player (the question's OWN side) one of the 8,007 labelled training players? The identity network of fold 0 (experiments/idnet2.py, weights data_proc/exp/idnet/<TAG>_fold0.pt) scores the own side of every … |
| `own_side2.py` | E29 check 2: proper null for "is the test player one of the labelled training players?". An identity network (as experiments/idnet.py t0: 256 wide, 4 layers, first 40 plies) is trained on the target sides of game folds 1-4 of 90% … |
| `own_side3.py` | E29 check 2c: test questions whose OWN side is identified most confidently as one training player - does that player's label agree with our own prediction (submission_d1q.csv; ~0.75 exact on the harness)? True members would agree … |
| `pair_memory.py` | Pair memory, measured inside the training set (2026-11-15 evening). On the test, an identified opponent o of a test player t has NO other recorded game with t (the organisers removed the games of the test players from the training … |
| `pair_memory2.py` | Pair memory as a natural experiment (2026-11-15 evening). The identity networks are cross-fitted by GAME fold (a hash of the game index, i.e. random): the network that scores game G has seen every other game except those of G's … |
| `pair_memory4.py` | 最後版本使用（建置鏈的紅線之一：配對記憶）。Pair memory, selection-free statistic (review of 2026-11-15 night; replaces the conclusion drawn from pair_memory2.py, whose comparison is biased towards 0: it keeps only games identified at >= .5 and then compares their … |
| `pair_memory5.py` | Pair memory of a candidate identity model that exists for ONE game fold only (pilot stage), as a difference against a reference model on the same design (the single-fold companion of pair_memory4.py; 2026-11-15 night; standard … |
| `prep.py` | E29 preparation: for every training game with handicap <= 1, the first J moves of each colour (absolute coordinates), saved as OWN[game, colour, j]. |
| `profile_leak_test.py` | E31 leak test of the rank profiles (experiments/oid_stack.py, OID_PROFILE=1), by perturbation instead of by reading the code: change the labels of ALL players of one player fold and recompute the profile features of that fold's … |
| `profile_local.py` | E29 idea check (2026-11-15): is a player's rank at game time related to WHICH opening they played? If a player's games with the same opening tend to be against opponents of the same label (beyond the player's overall profile), a … |
| `q_chan_stats.py` | Label-free comparison of the opponent-identity channel at QUESTION level: the harness evaluation questions (held-out training players; experiments/qset_big.py mode 'es', reproduced here with the same random stream and checked … |
| `rank_profile.py` | E29 idea (2026-11-15): replace the identified opponent's LABEL (the mode of that player's single-game ranks) by a RANK PROFILE of that player - the distribution of the labels of the players they were paired with in even games (in … |
| `rank_profile_grid.py` | E29: small grid over the rank-profile settings (threshold of the identifications used, prior strength, soft top-5 samples, one propagation step), measured as the conditional information over the current 12 identity features (see … |
| `selfest_gain.py` | Is the channel's SELF-ESTIMATED gain an honest predictor of the realised gain? For every harness evaluation: the expected-score margin of the new answer over the no-channel answer under the with-channel posterior (what … |
| `selfest_pernet.py` | Label-free: does averaging the question posteriors over the five identity networks (the test path of the E29 builds since 2026-11-15) deflate the self-estimated gain? Input: single-pipeline (D1, k = 0) test predictions with the … |
| `selfest_prod.py` | Label-free: the self-estimated gain of a production channel build over the no-channel models, per pipeline group and for the blend - the statistic that equals the realised gain in the harness … |
| `test_closure.py` | E29 check 5 (answer to the workflow's forensics agent): are the OPPONENTS in the test games labelled training players? (a) Single-game identification confidence under ONE network (heldout10_fold0: never saw the players with id % … |
| `test_link.py` | E29 step 3 (label-free on the test side): do the TEST players' games exist on the opponent side of training games? For every test question: opening model of the player (first J own moves of the question's colour) -> … |
| `test_link2.py` | E29 step 3 (label-free on the test side): do the TEST players' games exist on the opponent side of training games? For every test question: opening model of the player (first J own moves of the question's colour) -> … |
| `test_offset.py` | E29 diagnostic after the first public score (2026-11-15): on the test set the confidently identified opponents carry labels about 0.12 classes above what the training relation predicts from our own (identity-free) prediction of … |
| `test_path.py` | E29: how should the channel be applied to the TEST games - on the summary of the mean player posterior of the 5 fold networks, or on each network's summary separately with the channel outputs averaged (the training rows are … |
| `transfer_ratio.py` | E29 (review 2026-11-15): label-free transfer check of an identity network. Share of opponent sides whose largest player posterior exceeds a threshold, TEST games (one network at a time: test_f) against TRAINING games (each scored … |
| `twins.py` | E29 check 4: are there pairs of TRAINING players that the identity network cannot tell apart (the same account under two player ids)? If so, what is the relation of their labels? For every held-out target side (fold 0, network … |

### `diag_1116/`

| 檔案 | 說明 |
|---|---|
| `harness_anatomy.py` | Error anatomy of the harness questions with the R3 channel (oid_m12r): score by the share of games with a confidently identified opponent, by class, by size. |
| `ident_activity.py` | Label-free: training activity (games in the scoring model's training folds) of the player an identity file names as the opponent, among confident identifications, training opponent sides (fold 0, reweighted to the test's handicap … |
| `last_mover.py` | Who made the last recorded move: storing player (training) vs test player (test), per handicap x colour cell and per question length. Label-free. |
| `late_ply_cmp.py` | Review 2026-11-16 (lens: harness vs test validity of m2). Label-free comparison of TRAINING games (md_p320.npz rows = hd <= 1, >= 40 moves) and TEST games (md_test_p320.npz) in what the m2 tokens see: game length, plies 240-319 … |
| `oid_cmp_hd.py` | 最後版本使用（`chain_oid_h2.sh` 依題目讓先比例分層的比較，僅供參考）。Paired comparison of two channel versions (as experiments/oid_cmp.py, d1q form) BY THE HANDICAP-1 SHARE of the question (2026-11-16; a side print promised in the pre-registration of the role-matched profiles, for information only … |
| `oid_transfer_len.py` | 最後版本使用（建置鏈的紅線之一：增量轉移比）。Review 2026-11-16 (lens: harness vs test validity of the m2 board-aware identity network). Label-free train/test comparison of opponent-identity files (experiments/idnet_nbfuse.py / idnet_feats.py outputs; per-fold *_f<k>.npz or … |
| `pair_memory_new.py` | Review 2026-11-16: pair memory of the identifications a candidate ADDS over a reference (single-fold, the statistic of experiments/diag_1115/pair_memory5.py). G = a game of fold F stored under p, identified by the CANDIDATE as o … |
| `role_profile_checks.py` | Checks of the role-matched rank profiles of experiments/oid_stack.py (OID_PROFILE_ROLE=1; 2026-11-16). CPU only, no fit (OID_DUMP stops before the LightGBM). python -I experiments/diag_1116/role_profile_checks.py OIDFILE [WORKDIR] … |
| `self_mass.py` | Review 2026-11-16 (lens: harness vs test validity of m2). How much posterior mass does an identity network put on the STORING player p when it scores the OPPONENT side of p's game (before p is excluded)? The board-aware networks … |

### `diag_1117/`

| 檔案 | 說明 |
|---|---|
| `class_calibration.py` | Per-class calibration of the harness posterior (d1q form, three single-colour evaluations pooled) and the cost of a wrong class prior (2026-11-17). python -I experiments/diag_1117/class_calibration.py [XTAG] (default oid_m12r) … |
| `mt0_cmp.py` | Arm M of PLAN 2026-11-17 18:02: the multi-task set family (QLOSS=mt0 MT_DROP=0) on the m12r channel as a third family. python -I experiments/diag_1117/mt0_cmp.py Pooled over the three single-colour evaluations (D2 s0k0, D1 s0k0 … |
| `postproc_knobs.py` | Small post-processing knobs of the final blend, measured on the harness caches of one channel with NESTED cross-validation over player folds (2026-11-17). python -I experiments/diag_1117/postproc_knobs.py [XTAG=oid_m12r] … |
| `postproc_transfer.py` | Transfer check for the knobs of postproc_knobs.py (2026-11-17): does a family / size-version weight chosen on a single-group harness keep its sign on the production-shaped multi-group blend? Only the old channel oid2p has every … |
| `split_compare.py` | Label-free comparison of the public and the private test split for one submission (2026-11-17). Expectations and fault finding only - never used to choose or tune anything. Per question: size, colour, handicap-1 share, game … |

### `diag_1118/`

| 檔案 | 說明 |
|---|---|
| `fixed_downstream.py` | 2026-11-18: what happens when the identification gets stronger or weaker and NOTHING downstream is refitted? (validation of the "full-data refit": test games could be identified by networks trained on all training games, while the … |
| `gbm_hp_cmp.py` | Question-GBM hyper-parameter arms (PLAN 2026-11-18): GBM family of arm oid_m12r<TAG> against the production GBM family (oid_m12r) on the same questions. python -I experiments/diag_1118/gbm_hp_cmp.py EVALS TAG [TAG2 ...] EVALS e.g. … |
| `r5form_cmp.py` | 最後版本使用（採用規則的配對比較）。2026-11-18 (R6): paired harness comparison of two channel arms in the forms of the final blend. python -I experiments/diag_1118/r5form_cmp.py NEW_XTAG OLD_XTAG e.g. oid_mLr oid_m12r Pooled over the three single-colour evaluations … |

### `diag_1119/`

| 檔案 | 說明 |
|---|---|
| `harness_anatomy_r6.py` | 2026-11-19: error anatomy of the harness questions for the tables of docs/competition_report.md, chapter 陸 (parameterised copy of experiments/diag_1116/harness_anatomy.py). python -I experiments/diag_1119/harness_anatomy_r6.py … |

## `queues/`：訓練佇列與先導試驗的腳本（11/18–11/21）

這些腳本當時直接寫在 `runs/` 下執行（`runs/*.sh` 不進 git），這裡是當時的副本（11/25 只改了路徑寫法），所以註解裡的執行方式仍寫 `runs/<檔名>`。重現時複製到 `runs/` 再執行；執行中不要編輯。

| 檔案 | 說明 |
|---|---|
| `fuse_p1_f0.sh` | 2026-11-18: fold-0 fusions of the data-size pilot (m2x60): fixed parameters with swapped weights, and refitted parameters |
| `fuse_p2_f0.sh` | 2026-11-18: when the 40-epoch pilot m2L (fold 0) is done: fold-0 fusions (swap with fixed parameters; m2L instead of m2; m2L next to m2) and the two yardsticks |
| `fuse_p3_f0.sh` | 2026-11-18: P3 (m1L = m1 with 60 epochs), fold 0: fusion with m2L and the yardstick against m1 + m2L; releases the hold of the m2L queue at the end |
| `queue_m1L.sh` | 2026-11-18: m1L (m1 configuration, 60 epochs) folds 1-4 after the m2L folds (P3 passed: +0.0083 nats on top of m2L); four at a time (about 8.5 GB each) |
| `queue_m2L.sh` | 2026-11-18 (user approved the remaining four folds): m2L (m2 configuration, 40 epochs) folds 1-4, at most two at a time, each started when >= 21 GB of GPU memory are free |
| `queue_m2L_v2.sh` | 2026-11-18 v2 of runs/queue_m2L.sh (fold 1 was started by v1 at 17:21): folds 2-4, at most two at a time, each started when >= 21 GB of GPU memory are free, no fusion is running and runs/queue_m2L.hold is absent (fold-0 fusions of … |
| `queue_p4.sh` | 2026-11-19 P4 pilots, fold 0 (PLAN 16:43): capacity (m2B = 512 x 8, 40 epochs), longer training (m2E = m2 at 80 epochs, m1E = m1 at 120 epochs), 8 symmetries at inference. Run as: nohup bash runs/queue_p4.sh > runs/queue_p4.out … |
| `queue_p4c.sh` | 2026-11-19 P4 pilot C, fold 0 (PLAN 21:3x): the larger network again with half the learning rate (m2B at 1e-3 diverged in epoch 7). Do not edit while it runs. arg 1 = pid of the m2E training; starts when it has ended (28.2 GB … |
| `queue_p4c2.sh` | 2026-11-19 P4 pilot C, fold 0, version 2 (PLAN 21:27, 21:5x; MD_FAST=1 = faster training step, same mathematics): the larger network again with half the learning rate (m2B at 1e-3 diverged in epoch 7). Do not edit while it runs. … |
| `queue_p4v2.sh` | 2026-11-19 P4 pilots, fold 0, version 2 (PLAN 16:59): takes over from the first queue after its first stage (m2B training, 8-symmetry fusion) had started. Adds m2W = warm restart: the m2L weights + one more 40-epoch learning-rate … |
| `queue_p4x.sh` | 2026-11-20 P4 pilot X, fold 0 (PLAN 03:27 pre-registration): a third learning-rate cycle, m2X = m2W weights + 40 more epochs. Starts after pilot C's fusions. Do not edit while it runs. |
| `queue_p4y.sh` | 2026-11-20 pilot Y, fold 0 (PLAN 16:xx pre-registration): a FOURTH learning-rate cycle, m2Y = m2X weights + 40 more epochs. Starts when the five folds of m2X are done (so it does not delay R8); the fold-0 fusion retries if the GPU … |
| `queue_wr.sh` | 2026-11-20: warm-restart trainings of the m2-sized identity network, one fold after another (fast training step). Do not edit while it runs. bash runs/queue_wr.sh TAG INIT_TAG "FOLDS" [EPOCHS=40] e.g. m2W m2L "1 2" |
| `queue_wr_m2X_24.sh` | 2026-11-20: third-cycle folds 2 and 4 of m2X, started only after the R7 chain's fusion (which has no retry) has finished, so that at most two trainings share the GPU with it. Do not edit while it runs. |
| `r7_harness_repair.sh` | 2026-11-20 18:5x: repair of the R7 harness arm. The D1 s0k0 evaluation of oid_mWr died with a CUDA out-of-memory error at 18:19 (the GPU was full because of a duplicated m2X training; PLAN 18:36), so chain_oid_h2.sh stopped and … |

## 其餘腳本（183 支，依檔名排序）

| 檔案 | 說明 |
|---|---|
| `add_cnn_side.py` | Append per-side CNN logits (src/cnn_game_logits.py --by-side: logits_t over the target's moves, logits_o over the opponent's) to a per-game table as cnnt_0..9, cnnt_exp and cnno_0..9, cnno_exp (centred like stack.add_cnn), for the … |
| `add_hsl_table.py` | Append per-game human-SL model outputs (src/hsl_game_logits.py npz: key, feat[13]) to a kata_games table as columns hsl_0..hsl_9, hsl_beta, hsl_beta_sd, hsl_n. python experiments/add_hsl_table.py data_proc/kata_gamesA.pkl … |
| `add_seq_table.py` | Append the out-of-fold outputs of the move-sequence Transformer (runs/<name>/oof.npz from src/seq_train.py: key, logits[10]) to a kata_games table as stacker features: seq_0..seq_9 (centred logits), seq_exp (expected rank index) … |
| `adv_mix.py` | Is the train/test difference label shift only? Adversarial validation (training games vs test games, 337 per-game features without the CNN logits, handicap >= 2 games removed from the training side because the test has none) with … |
| `balance_check.py` | Is the test set class-balanced (the design is 400 questions per file, exactly 100 per question size; 10 classes -> maybe 10 per class per size)? Label-free evidence and the value of exploiting it. (1) Forward test: expected … |
| `balanced_train.py` | If the test set is class-balanced (the training set has exactly 100,000 games per class; the test has exactly 100 questions per size), the target is the class-averaged score (macro), and our question models are trained on the … |
| `batch_cmp.py` | 2026-11-11 batch comparison on the C3 harness caches (mode e, 15,648 questions): soft-target question GBMs (SDG, caches gbm*_g50), soft-target multi-task set models (SDM, set*_mt0sdm50), self-distilled set models (sd50) and the … |
| `bcts_check.py` | BCTS class-bias check (research/reports/圍棋段位預測架構調查.md direction #38; Alexandari et al. 2020): on the 15,648-question OOF probabilities of the production blend (GBM 0.5 + set 0.5 of the qset_big caches; also the +mt0 candidate) … |
| `blend3_cv.py` | Which blend for the final file? Three kinds of pipelines with the production question features (src/qfeat.py version 2), on the questions of blend_cv.py: old random-symmetry (A+B: runs/cv_ABa0_v5 + cv_ABo0), new random-symmetry … |
| `blend4_cv.py` | Final blend with the question-level set models (experiments/qset.py --arm ...): per pipeline the question GBM (cache of blend3_cv.py) and the set model, on the questions of blend_cv.py. Base: the production blend new + new1 + c1 + … |
| `blend_cv.py` | Blends of stackers on the questions of pair_cv.py: question-level GBM5 per arm (cached in data_proc/exp/qprob), then probability means, paired over players against base. python experiments/blend_cv.py SEED base1 is the control … |
| `blend_xch_cmp.py` | E33 (2026-11-15, review of the d1qz build): the production blend of pipeline groups WITH the opponent-identity channel, every group answering the same single-colour questions (caches of experiments/chain_blend_xch.sh: REF C3 … |
| `build_sym.sh` | Per-game tables with a symmetric feature set for the opponent side (AICUP_SYM_OPP=1), from the per-move shards already extracted. |
| `c1_cv.py` | More analysed games inside the opponent-channel pipeline: a pipeline trained on A+B+C1 (every player >= 10 games; full stacker runs/cv_ABC1a0_v5 + opponent stacker runs/cv_ABC1o0) against the current one on A+B (runs/cv_ABa0_v5 + … |
| `chain_blend_xch.sh` | E33 (2026-11-15, review of the d1qz build): the production blend D1:2,C3:1,C1:1,F:1 was chosen without the opponent-identity channel, and the harness measured the channel only on D2 / D1. Here every production group (and D2) … |
| `chain_blend_xch_d2.sh` | E33 validation (2026-11-15): the D2 group itself on the D2 questions of another question seed (K 0), with and without the channel (t2 + rank profiles, XTAG oid2p); the other groups come from experiments/chain_blend_xch_long.sh … |
| `chain_blend_xch_long.sh` | E33, long questions (2026-11-15): the C3 questions of chain_blend_xch.sh are short in single-colour mode (mean 8.3 games, 3% with 15 or 20), but half of the test questions have 15 or 20 games and the C1 / F question models only … |
| `chain_c1.sh` | Round C stage TAG (C1: every player >= 10 analysed games) in the opponent-channel pipeline: one full stacker and one opponent stacker on A+B+C*, paired comparison with the current pipeline (experiments/c1_cv.py). bash … |
| `chain_cx_sub.sh` | Round C data in the production pipeline (opponent channel + extras, src/qfeat.py version 2). bash experiments/chain_cx_sub.sh C1\|C2\|C3 Waits for that stage of KataGo round C, then: 5 full stackers cv_AB<TAG>d{k}_v5 (same 362 … |
| `chain_dx_qset.sh` | After experiments/chain_dx_sub.sh <TAG>: question-level set models for the round-D pipelines (both sets, as chain_qset_sub.sh), their predictions on both test extractions, and the blend of everything: per model family (question … |
| `chain_dx_sub.sh` | Round D data in the production pipeline (as experiments/chain_cx_sub.sh, one stage further). bash experiments/chain_dx_sub.sh D1\|D2 Waits for that stage of KataGo round D, then: 5 full stackers cv_AB<TAG>d{k}_v5 and 5 opponent … |
| `chain_e02.sh` | E02 (H3, research/experiment_roadmap.md; approved by the user 2026-11-07 16:45): the 92,273 round-C games (C1+C2+C3) re-extracted with FIXED symmetry (katago/an_fixed.cfg, nnRandomize=false; main net + 11 human profiles in one … |
| `chain_fix.sh` | After the full fixed-symmetry re-extraction: table in the same row order as cv_AB_v5, stacker with the same 349 features, paired comparison on identical questions. |
| `chain_hsl.sh` | After test day: build the human-SL fine-tuning shards (CPU) once the KataGo extraction is over, then, once v6 has finished on the GPU, fine-tune the human-SL network (hsl1) and afterwards train v7 = v6 settings + Bradley-Terry … |
| `chain_hsl2.sh` | Once v6 is done: human-SL fine-tune (hsl1) and v7 (= v6 settings + Bradley-Terry head, 30 epochs) share the GPU at the same time. |
| `chain_hsl_stack.sh` | After the human-SL fine-tune: its per-game outputs for the stacker games (GPU inference next to v7), tables with hsl_* columns, 5 stackers (v5 all-move logits + hsl features), paired comparison against the v5 all-moves stackers. |
| `chain_infoS_sub.sh` | E26 production build (2026-11-11): as experiments/chain_info_sub.sh (question models WITH the info features of src/qfeat.py), but every training question is drawn from games of ONE colour (--same-colour; the test questions are … |
| `chain_info_d2.sh` | 2026-11-11 (relaxed adoption rule): the D2 group (40 analysed games per player) for the info candidate - question GBMs and set models WITH the info features (agg_gbmI / agg_gbmIN, qsetI / qsetIN) for the five D2 pipelines and … |
| `chain_info_sd.sh` | 2026-11-11 (relaxed adoption rule): self-distilled set models WITH the info features (src/fit_qset.py --info --sd 0.5: soft targets from cross-fitted teachers, E16) for the groups of the new candidate (D2, D1, C3; 15 pipelines) … |
| `chain_info_sub.sh` | E25 production build (2026-11-11): question GBMs and set models WITH the info features of src/qfeat.py (who made the last move; direction of the handicap-1 games) for every pipeline of the production blend, under NEW prefixes … |
| `chain_mt_sub.sh` | Third set family of the production blend: the multi-task set model (src/qset_mt.py, fit_qset.py --mt; harness QLOSS=mt0, PLAN 2026-11-07 16:10) for every pipeline of the d1q blend (D1, C3, C1, fixed), two sets per pipeline like … |
| `chain_nset_sub.sh` | Question models trained on test-like question sizes (src/fit_agg_gbm.py --nset 5,10,15,20, saved as agg_gbmN_s*.txt next to the uniform agg_gbm_s*.txt) for the 10 v5 pipelines (random symmetry cv_AB{,r1..r4}_v5, fixed symmetry … |
| `chain_oid_t2.sh` | E29, second identity network (t2: 384 wide, 6 layers, 40 epochs; experiments/idnet2.py per fold): wait for the last fold, extract the features without the EM prior (experiments/idnet_feats.py; per-network test summaries), build … |
| `chain_oid_t2h.sh` | E29, second identity network (t2), harness stage (2026-11-15 afternoon; replaces the automatic production step of chain_oid_t2.sh): wait for the last fold, extract the features (per-network test summaries and top-5 lists), build … |
| `chain_opp_sub.sh` | Opponent channel + pooled extras in the production pipeline (src/qfeat.py version 2), for the 10 v5 pipelines: opponent-side stackers cv_ABo{0..4} (random symmetry tables) and cv_ABfo{0..4} (fixed symmetry table), same seeds and … |
| `chain_qset_sub.sh` | Question-level set models (src/fit_qset.py, PLAN 2026-11-06 10:50) for every pipeline of the production blend: two sets per pipeline like the question GBMs (qset: sizes 1-20; qsetN: sizes 5,10,15,20), their test predictions … |
| `chain_review_es.sh` | Follow-up of the 2026-11-08 harness review (research/reviews/2026-11-08_harness.md, findings 1-2): (1) test-like evaluation: ONE colour per question (as every test question) drawn from the D2 games (40 per player, so 15/20-game … |
| `chain_round_c.sh` | KataGo round C (random symmetry, main net + 11 human profiles in one pass): every player brought to 10, then 15, then 20 analysed games (experiments/select_round_c.py). Waits until the v7 chain has its logits (GPU free). After … |
| `chain_round_c_stack.sh` | After KataGo round C: v6 all-moves logits for the C tables, 5 + 5 stackers on A+B+C (v5 logits, v6 logits), paired comparison with the old all-moves stackers (experiments/roundc_cv.py), question models (uniform agg_gbm + test-like … |
| `chain_round_d.sh` | KataGo round D (random symmetry, main net + 11 profiles): every player to 30, then 40 analysed games (experiments/select_round_d.py). Starts after the second test extraction (TEST2_DONE). After each stage: per-game table + v5 … |
| `chain_seq_stack.sh` | Move-sequence Transformer inside the pipeline: out-of-fold seq features appended to the tables, 5 random-symmetry stackers on them (cv_ABs{0..4}_<name>), paired comparison with the v5 all-moves stackers (blend_cv.py --arms seq). … |
| `chain_test2.sh` | Second random-symmetry KataGo extraction of the test games (data_proc/test_feats2), predicted with the new C3 pipelines (both question-model sets); averaging the two extractions averages the engine's feature noise on the test … |
| `chain_v6stack.sh` | Does v6 beat v5 inside the final pipeline? v6 logits from every move, 5 random-symmetry stackers on them, question models, paired comparison against the v5 all-moves stackers (experiments/run_allmoves.sh must have produced … |
| `chain_v6sub.sh` | v6 into the submission: question models for the 5 random-symmetry v6 stackers, 5 fixed-symmetry v6 stackers + their question models, v6 predictions on the test features already extracted (random and fixed), 4-file blend (v5 random … |
| `chain_v7stack.sh` | Does v7 (v6 + Bradley-Terry strength head) beat v5/v6 inside the final pipeline? v7 logits from every move, 5 random-symmetry stackers on them, question models (inside blend_cv), paired comparison against the v5 all-moves stackers … |
| `check_table.py` | Do the test-path features equal the training table on the same games? Uses the fake test (its games are training games, data_proc/fake_test/dups.csv maps them). python experiments/check_table.py … |
| `color_bias.py` | Do the question models (trained on mixed-colour questions, as production) read same-colour questions with a bias? The test questions are all one colour, and on the test set white questions are answered 0.7 ranks higher than black … |
| `d1qm_check.py` | Checks of the multi-task candidate submission_d1qm.csv (experiments/chain_mt_sub.sh; PLAN 2026-11-07 16:10): the blend is rebuilt from the per-pipeline probability files with the chain's weights (GBM family 1 - W, set family W … |
| `d2_check.py` | （檔頭沒有說明）提交檔檢查（800 列、題號、順序、標籤）、候選檔之間的差異題數與期望差；以機率檔重建 d2q／d1q／qs 的混合並確認重現答案（11/07；`docs/RUNBOOK.md` §1）。 |
| `diff_subs.py` | How many answers differ between two submission CSVs. python experiments/diff_subs.py a.csv b.csv |
| `dup_check.py` | Do any two test questions come from the same player? Label-free check with the opening fingerprints of experiments/overlap_check.py. Each question is the TF-IDF bag of its games' opening tokens; statistic = a question's best … |
| `e02_prod.py` | E02 follow-up: the fixed-symmetry pipeline FC3 against / inside the production candidate (harness form of submission_d1qm: GBM family = mean of C3 and D2 question GBMs, set family = mean of C3, D2 and mt0 set models, then 50/50 … |
| `es_mt0_cmp.py` | Single-colour (test-like) check of the mt0 third set family: caches of qset_big.py mode "es" with REF D2 on the D2 pipeline (data_proc/exp/qbig/*_D2k0_q0esRD2.npy and *_D2mt0k0_q0esRD2.npy; review follow-up of 2026-11-08). Forms … |
| `ess_cmp.py` | 2026-11-11 single-colour TRAINING questions on the D2 tables (E19): d1qm form with mixed-colour training (production recipe) against the same form with single-colour training questions, on the single-colour evaluation questions of … |
| `extrap.py` | Does the question-level model extrapolate to question sizes it was not trained on? The test questions have 5/10/15/20 games; the analysed training players have 6 (median), validation players 14-16, so the deployed question GBMs … |
| `fixed_sym_eval.py` | Does a shared NN symmetry across profiles (nnRandomize=false) carry more signal? Same games, same trained per-game models (each fold's model on its held-out players), only the KataGo features change: random-symmetry table vs … |
| `fixed_sym_retrain.py` | Fair test of fixed vs random NN symmetry: the same 4,800 validation-player games, a per-game LightGBM retrained from scratch on each feature version (same folds over players, same CNN logits, only the KataGo features differ) … |
| `fp.py` | Opening-fingerprint tokens shared by the player-matching checks (see experiments/overlap_check.py). |
| `help_dx_qset.sh` | Helper for experiments/chain_dx_qset.sh <TAG>: fits the question-level set models (qset, qsetN) of the given pipelines with exactly the chain's commands as soon as their stackers exist; the chain skips a pipeline whose … |
| `help_dx_qsetpred.sh` | Helper for experiments/chain_dx_qset.sh <TAG>: the set-model test predictions (qsetN / qset x both test extractions) with exactly the chain's commands, in REVERSE order, so they can start as soon as the set models exist (before … |
| `help_dx_stack.sh` | Helper for experiments/chain_dx_sub.sh <TAG>: builds the stackers of the LAST pipelines (default k = 4, then 3) with exactly the chain's commands while the chain works through k = 0, 1, 2; the chain skips a pipeline whose … |
| `hsl_build.py` | Build KataGo-format inputs for fine-tuning the human-SL network on rank labels: per rank N training games (train players) and M validation games (val players), the target player's moves (at most --cap evenly spaced), bit-packed. … |
| `hsl_cpol.py` | E11 pilot (PLAN 2026-11-07 17:30, the user's "replace the model from the bottom"): KataGo's human-SL network fine-tuned as a CLASS-CONDITIONED MOVE MODEL on this competition's games - our own humanSL on the D..6D scale - instead … |
| `hsl_cpol_post.py` | E11 post-hoc yardstick check (exploratory, NOT the pre-registered test). The pre-registered LightGBM yardstick gave cpol 0.2418 vs base 0.2513 single-game acc (-0.95 pt -> close), but the raw summed-log-likelihood argmax of the … |
| `hsl_feat_speed.py` | How fast does KataGo's own python feature builder (external/katago_src/python, MIT) produce the 22 binary + 19 global input features? One test game, one process. |
| `hsl_meta_probe.py` | Does the human-SL net's metadata conditioning (source / time control / date) change how well its rank profiles separate our ranks? (PLAN 2026-11-07; literature survey: KataGo's built-in rank_* profiles are hard-wired to KGS … |
| `hsl_probe.py` | Load KataGo's human SL checkpoint (b18c384nbt-humanv0.ckpt, KataGo Neural Network License) with KataGo's own python code, run a few test-game positions through it and report: config, parameter count, played-move probability … |
| `hsl_probe2.py` | Is there rank information in the frozen human-SL trunk beyond our KataGo features? Sample games, per target move: trunk mean-pool (384), trunk at the played move (384), log p(played \| rank unknown), per game the mean (and std of … |
| `hyst_cmp.py` | Hysteresis decision rule (2026-11-15, after the first public score of the E29 file): answer = the reference answer (the same models WITHOUT the channel, i.e. submission_d1q.csv in production) unless the new posterior prefers its … |
| `idnet.py` | 第一版，目前版本沒有使用。E29 (2026-11-15): player-identity network - which labelled training player is the anonymous OPPONENT of a game? Input: the first L plies of a game (absolute coordinates) with a marker on the moves of the side to identify and that … |
| `idnet_merge.py` | E29: merge the per-fold outputs of experiments/idnet2.py (TAG L EPOCHS FOLDS ONLYFOLD -> data_proc/exp/idnet/oid_<TAG>_f<k>.npz) into oid_<TAG>.npz (same fields as a full run: every training game is scored by the network of its … |
| `label_noise_diag.py` | E05 diagnostic (H4): where do the question-level errors sit? Per player of the big evaluation (15,648 questions, C3 caches of experiments/qset_big.py, seed 0, pipeline 0, mode e): activity = number of the player's games in the … |
| `lb_consistency.py` | Consistency check of the harness against the public leaderboard for the three scored blends (2026-11-11): d1q (GBM .5 + set .5, 0.7502214), d1qm (GBM .5 + set .25 + mt0 .25, 0.7423199), m75 (GBM .25 + mt0 .75, 0.7330972). For each … |
| `lb_consistency2.py` | Consistency of the harness with the public leaderboard, second round (2026-11-12): the three files uploaded on 2026-11-12 against submission_d1q.csv. d1q 0.7502214 \| d1qm 0.7423199 \| m75 0.7330972 \| d1qi 0.7432396 \| d2qi 0.7429805 … |
| `learning_curve.py` | Learning curve of the first-level stacker: each player's KataGo-analysed games subsampled to 50% / 75% (at least 1) versus all of them (runs/cv_ABa0_v5, all-moves CNN logits). OOF single-game accuracy and logloss on the games … |
| `linagg.py` | E20 diagnostic 4 (2026-11-11): is the information of the extra evidence channels extractable at the QUESTION level by a plain linear model? Evaluation questions = those of the harness (C3 pipeline 0, mode e, folds by player). For … |
| `make_blend.py` | Build a submission from the 36 per-pipeline probability files with other family weights (no retraining), 2026-11-11. Families: question GBMs (agg_gbmO / agg_gbmON), set models (qset / qsetN), multi-task set models (qsetM … |
| `make_hyst.py` | Hysteresis version of a candidate (2026-11-15): the answer of the reference file (the same models without the channel: submission_d1q.csv) is kept unless the candidate's own posterior prefers its answer by an expected-score margin … |
| `merge_seeds.py` | Merge single-seed stackers (stack_cv.py --seed-start k) into one directory, as predict_stack.py expects: all model_f*_s*.txt, out-of-fold probabilities averaged. python experiments/merge_seeds.py runs/cv_OUT runs/cv_seed0 … |
| `mt_framework.py` | 最後版本使用（harness 的多任務臂：`qset_big.py` 以 `QLOSS=mt0` 載入；正式的模型在 `src/qset_mt.py`）。Multi-task set model for rank prediction (research 2026-11-07, user's "Multi-Task & Hybrid Framework" request). Input: a question = a set of per-game feature vectors [B, L, D] (the tokens of src/qset.py: stacker evidence of both … |
| `mtconf_cmp.py` | 2026-11-11 pre-registered confirmation of the blend form F* = GBM .25 + mt0 .75 against the d1qm form (GBM .5 + set .25 + mt0 .25); PLAN 2026-11-11 04:25 / 04:28, metric corrected 04:32 (eq). Metric "nat": per evaluation, the … |
| `natmix_weights.py` | 2026-11-11: blend weights under the test-like metric. Two harness caches: C3 pipeline 0 mode e (mixed colours, 15,648 questions) and D2 mode es (single colour, 15,330 questions). Metric "nat": questions of size 5/10/15/20 only … |
| `nice_d2.sh` | Everything on this machine is CPU-bound (14 cores): give the round-D1 rebuild (chain_dx_sub.sh D1 + chain_dx_qset.sh D1) the CPU by lowering the priority of the round-D2 KataGo and its feeder while those chains run; KataGo then … |
| `nn_stack.py` | A second model family for the first level: a per-game MLP on the same features, the same games and the same player folds as the LightGBM stacker runs/cv_AB<TAG>d{k}_v5 (out-of-fold over players). Question: does the mean of both … |
| `noise_an.py` | How much of a single game's KataGo features is NN-symmetry noise? Same games extracted repeatedly: R = random symmetry per NN eval (analysis.cfg), F = same fixed symmetry for all nets of a position (nnRandomize=false + rotated … |
| `noise_run.sh` | Symmetry-noise experiment on 128 fake-test games: 2 random runs, fixed symmetry twice, and the other 7 symmetries. Finished runs are skipped on restart. |
| `offset_analysis.py` | What explains the persistent per-player offset (the player's games look systematically stronger/weaker than the label)? Players with >= 12 analysed games. Per-game estimates: stacker OOF expected rank, human-SL posterior rank of … |
| `oid_run.py` | E29: turn an opponent-identity file (experiments/idnet.py or the naive-Bayes version) into a pseudo first-level run that experiments/qset_big.py can read as an extra evidence channel (XCH=...): runs/cv_AB<GROUP>oid<TAG><K>/oof.npz … |
| `oof_alt.py` | Out-of-fold predictions of an existing stacker with OTHER cnn_ logits (e.g. computed from every move instead of 48): what the test-day pipeline actually does when the stacker was trained on capped logits. Each fold's model … |
| `open_nb.py` | Opening style as a rank signal of its own (no KataGo, all 1M games): multinomial naive Bayes on the opening-fingerprint tokens of a game (experiments/fp.py), fold-crossed over players with the stacker folds -> per-game … |
| `overlap_check.py` | Are the test players among the 8,007 training players? Label-free test with opening fingerprints. Token = (colour of the player, first L plies of the game in canonical board orientation), L in 4..20; a player is the TF-IDF bag of … |
| `own_cmp.py` | E15 comparison (review 2026-11-08, models #3): do the C1 / F pipelines (question models trained on <= 16 games per player) hurt the set and MT families on 15/20-game questions? Caches of experiments/qset_big.py mode e, K 0 (OWN=1 … |
| `pair_cv.py` | Paired comparison of stackers on identical simulated questions (5-20 games, players with >= 9 games, as agg_q2) with the question-level GBM (5 models, fold-crossed over players). python experiments/pair_cv.py SEED … |
| `persistence.py` | E20 diagnostic (2026-11-11): how persistent is the error of each first-level evidence channel across a player's games? For every stacker run: expected class E of the out-of-fold probabilities, turned into an unbiased measurement … |
| `persistence_mix.py` | E20 diagnostic 2 (2026-11-11): best linear mix of evidence channels for an n-game question under a Gaussian picture. Every channel's expected class is turned into an unbiased per-game measurement of the label … |
| `persistence_screen.py` | E20 diagnostic 3 (2026-11-11): which per-game quantity would reduce the error of an n-game question if the question models had it as one more evidence channel? Gaussian picture of experiments/persistence_mix.py. Base set = what … |
| `pool_sim.py` | How well could a rank question be linked to a candidate pool of 400 players x 100 games (the layout of the player-identification track)? Simulated on TRAINING data only (2026-11-11; the real candidate pools are not downloaded … |
| `prior_adapt.py` | Decoding under an unknown test class prior. Simulated tests of 800 questions (sizes 5/10/15/20 from experiments/qset_big.py; blend GBM x 0.4 + set x 0.6 of pipeline C3 d0) drawn with the class mix natural^l for a known l … |
| `prior_adapt2.py` | Free-form but regularised estimate of the test class prior (MAP-EM: Saerens et al. EM with a Dirichlet prior of kappa pseudo-questions per class centred on the balanced mix) against the one-parameter estimate of … |
| `prior_diag.py` | what the model itself expects for the two files on the public questions |
| `prior_fit.py` | Is the real test consistent with an exactly class-balanced design (80 questions per class of 800)? Goodness of fit of the free-form MAP-EM class-mix estimate (experiments/prior_adapt2.py, kappa = 25): its sampling distribution on … |
| `prior_hd.py` | The test-prior analysis of experiments/test_lambda.py / prior_adapt.py / prior_fit.py redone under test-like conditions: simulated questions from handicap <= 1 games only (experiments/qset_big.py 0 0 e: production-style question … |
| `prior_pairs.py` | How informative is a paired public upload (natural decoding vs the prior divided out to the power alpha) about the class mix of the test? From the large test-like evaluation (experiments/qset_big.py caches, C3 pipeline 0, question … |
| `qbig_any.py` | Paired comparison of any caches of experiments/qset_big.py that share the evaluation questions. python experiments/qbig_any.py SEED K SPEC0 SPEC1 ... SPEC = TAG/SUFFIX, e.g. C3/es C3/esS D1/esRD1 (SUFFIX = MODE + 'R<REF>' if REF … |
| `qbig_cmp.py` | Paired comparison of pipelines on the same evaluation questions (caches of experiments/qset_big.py, which draws the questions of every TAG from the games of the C3 pipeline). Per TAG: question GBMs (two sets) x 0.5 + set models … |
| `qbig_kavg.py` | Review follow-up (2026-11-08): the harness scores ONE pipeline (K=0) while production averages the 5 pipelines of every group. This script uses the mode-e caches of all five C3 pipelines … |
| `qbig_part.py` | Partial paired comparison from the caches of experiments/qset_big.py that exist so far (question GBMs / set models separately). python experiments/qbig_part.py TAG [TAG ...] against C3, seed 0, pipeline 0, mode e |
| `qfeat.py` | Question-level features that target the persistent player offset (experiments/offset_analysis.py): pooled win rate (final winrate of the target), the human-SL rank estimate of the target's moves and of the opponents' moves and … |
| `qinfoS_cmp.py` | E26 (2026-11-11): info features (E25) + single-colour training questions (E19). d1q form (GBM .5 + set .5) on single-colour evaluation questions. Versions of the question models: base (no info, mixed-colour training = production) … |
| `qinfo_cmp.py` | E24 / E25 (2026-11-11): question models with the info features (who made the last move, direction of the handicap-1 games; qset_big.py PAR / H1S, tag x<XTAG>) against the same models without, pooled over several single-colour … |
| `qlin_big.py` | Linear question family for the big evaluation (research/reports/圍棋段位預測架構調查.md, direction #32; PLAN 2026-11-08): the same 15,648 evaluation questions and the same simulated training questions as experiments/qset_big.py (same … |
| `qraw.py` | Question model on the game-averaged RAW per-game features (the 349 stacker inputs), instead of on the per-game model's evidence: a per-game model weighs a feature by its single-game signal-to-noise; a feature that is noisy within … |
| `qset.py` | Question-level set model (token = one game): a small Transformer / attention-pooling network over the per-game outputs of the production pipeline (evidence of the full stacker and of the opponent stacker, human-SL curves of both … |
| `repair_qset_meta.py` | 2026-11-12 repair: src/fit_qset.py briefly (2026-11-11 23:12 - 2026-11-12 01:45) wrote the self-distillation weight under the meta key 'sd', which is the per-feature std of the token normalisation; the duplicate key overwrote the … |
| `roundc_cv.py` | Round C (every player brought to 20 KataGo-analysed games) inside the pipeline: stackers trained on A+B+C (runs/cv_ABCa{0..4}_v5 with v5 all-moves logits = c, runs/cv_ABCa{0..4}_v6 with v6 logits = d) against the old all-moves … |
| `run_allmoves.sh` | Train/test mismatch found 11/04: the stackers' cnn_ features were computed from 48 target + 48 opponent moves per game (cnn_game_logits.py default --cap 48), while predict_stack.py feeds every move of a test game. Recompute the … |
| `run_bag.sh` | Seed bagging of the first level, random and fixed symmetry, then the comparison with seed noise averaged out. |
| `run_bag2.sh` | Five full pipelines per symmetry setting: the clean comparison, then question models for all of them (test day needs one set). |
| `run_blend.sh` | Fixed-symmetry stacker's question models (needed by any test-day path that uses it), then the blend comparison: fixed + extra features, and a seed control for plain variance reduction. |
| `run_cap.sh` | E09 validation: question GBMs with the training-size cap 20 (qset_big.py since 2026-11-07 12:44; fit_agg_gbm.py likewise) vs the caches trained before the cap. The cap only matters for pipelines with > 20 games per player (D1: 30 … |
| `run_channels.sh` | E20 (2026-11-11): evidence channels with (possibly) different persistence across a player's games. First-level stackers on subsets of the target-side features of the tables of group $1 (C3 \| D2), same folds / seed as the … |
| `run_cnnside.sh` | Per-side CNN logits (v5) for the analysed games, appended to the symmetric tables; one-side stackers with them; question-level channels. |
| `run_cpol.sh` | E11 pilot: class-conditioned humanSL fine-tune (experiments/hsl_cpol.py) then the yardstick probe on val-player games. runs/cpol.out |
| `run_e03.sh` | E03 (research/experiment_roadmap.md): one experimental pipeline bundling three small review items against C3: (b) the per-move x_/y_/e_ features kept (A/B tables rebuilt from their shards, which do contain ent_human/rank_human for … |
| `run_esS.sh` | 2026-11-11: single-colour TRAINING questions (mode S) on the D2 tables (40 games per player, so 15- and 20-game single-colour training questions exist; the earlier S evaluations used C3 / D1 with at most 10 / 15 games per colour). … |
| `run_esS2.sh` | 2026-11-11 05:32 pre-registered confirmation of single-colour training on D2 (PLAN): pipeline 1, question seed 1; mixed-colour training (es) and single-colour training (esS), base families and mt0. Two chains in parallel. |
| `run_lc.sh` | Learning curve of the first-level stacker (experiments/learning_curve.py): subsample tables, two stackers, comparison. |
| `run_long.sh` | 2026-11-11: score as a function of the number of games beyond 20 (question sizes 5/10/20/30/40 on the D2 tables, mixed colours): how much a question would gain if more games of the same player were available. Base families, then … |
| `run_mismatch.sh` | What the capped-logit stackers score when questions carry all-move logits (the test-day condition), paired against consistent arms. |
| `run_mt_ablation.sh` | E10b/E10c: ablations of the multi-task set model (research/experiment_roadmap.md): no small-loss filter; no filter and no contrastive head. |
| `run_mtconf.sh` | 2026-11-11 confirmation runs for the pre-registered blend form F* = GBM .25 + mt0 .75 (PLAN 2026-11-11 04:25): mt0 set models on four evaluations that had no mt0 cache before. Two chains in parallel on the GPU. |
| `run_nn_variants.sh` | Per-game MLP variants on the C3 pipeline 0 (experiments/nn_stack.py); only the per-game summary lines are kept. |
| `run_nn_variants2.sh` | Second batch of per-game MLP variants on the C3 pipeline 0 (experiments/nn_stack.py): more seeds, wider + deeper with more dropout, label smoothing. |
| `run_nobest.sh` | Review follow-up (research/reviews/2026-11-08_data_features.md, finding 2): the 55 `*_best*` features correlate only 0.25-0.32 between the two test extractions (random-symmetry noise). Pipeline 0 of C3 rebuilt without them (full … |
| `run_nset2.sh` | second_nset.py with the both arm (uniform + test-like question models averaged), two question seeds. |
| `run_own.sh` | E15 (review 2026-11-08, models #3): the C1 and F pipelines (<= 16 games per player in their tables) were never validated on 15/20-game questions; their GBM family was checked by the reviewer (neutral), the set / MT families were … |
| `run_pair1.sh` | （檔頭沒有說明）以兩個題目種子執行 `pair_cv.py`：`cv_AB_v5` 對 `cv_ABx_v5`（另含 `+qx`）。 |
| `run_par.sh` | E24 (2026-11-11): question models with the parity winner (PAR=1 of experiments/qset_big.py). Usage: run_par.sh GROUP MODE REF [SEED K] e.g. run_par.sh C3 e C3 -> caches *_xpar*; base families first, then mt0 (GBM caches copied). … |
| `run_player_curve.sh` | Learning curve over the number of training PLAYERS (PLAN 2026-11-07): stackers and question models trained on 50% / 25% of the players (nested subsets), evaluated on the same 15,648 questions as the full C3 pipeline … |
| `run_profile_ablation.sh` | What is one in-between humanSL profile worth now? (PLAN 2026-11-07) Decides whether a further human-only KataGo pass (rank_5k / 7k / 2d) is worth the GPU hours. Three pipelines on the C3 tables, pipeline 0, all without the … |
| `run_qbig_color.sh` | Same-colour questions (as the test): question models trained on mixed-colour questions (production) against trained on same-colour questions, both evaluated on the same same-colour evaluation questions (handicap <= 1 games). bash … |
| `run_qbig_dx.sh` | As soon as the first full + opponent stacker of a round-D stage exist: the large test-like evaluation (experiments/qset_big.py, evaluation questions from handicap <= 1 games of the C3 game set) for that pipeline, and the paired … |
| `run_qbig_hd.sh` | big evaluation with test-like handicap (no handicap >= 2 games in the questions): standard training, then handicap-matched training |
| `run_qbig_nn.sh` | Question-level effect of the per-game MLP (experiments/nn_stack.py): the large test-like evaluation with the first-level evidence replaced by the mean of stacker and MLP (MC3) and by the MLP alone (NC3), paired with the C3 … |
| `run_qinfo.sh` | E24 / E25 (2026-11-11): question models with extra label-free per-game information (switches of experiments/qset_big.py). Usage: run_qinfo.sh XTAG GROUP MODE REF [SEED K] XTAG: par (PAR=1: who played the last move) \| h1 (H1S=1 … |
| `run_qset.sh` | variants of the question-level set model (experiments/qset.py), two question seeds each |
| `run_qset_arms.sh` | set models (experiments/qset.py, default configuration) for the other pipelines of the production blend, one question seed per call; then the blend study (experiments/blend4_cv.py). bash experiments/run_qset_arms.sh SEED |
| `run_reps.sh` | Question GBMs trained on 18 (instead of 6) simulated questions per player (QREPS=18, caches r18); set-model caches copied from C3 so the comparison isolates the GBM change; compared with the cap-20 caches (run_cap.sh) which differ … |
| `run_sd.sh` | E16 self-distillation / player-level label refinement of the question-level set models (user request 2026-11-08 20:55; PLAN 21:10). QLOSS=sd experiments/qset_big.py 0 0 e C3: cross-fitted teachers (2 per held-out training fold) -> … |
| `run_sdinfo.sh` | 2026-11-11 (relaxed adoption rule): does self-distillation of the set family (E16) still help with the info features on single-colour questions? QLOSS=sd students (alpha 0.5) with PAR=1 H1S=1 (tag pq); caches set*_<G>xpqsd50*. … |
| `run_se.sh` | SE network features: per-game tables + stacker retrain + paired comparison with the current stacker. |
| `run_second.sh` | （檔頭沒有說明）以兩個題目種子執行 `second_level.py`（第二層變體）。 |
| `run_seq_var.sh` | Fold-0 variants of the move-sequence Transformer (model-level screening before the stacker comparison): one "name\|args" per line on stdin. printf 'seqv_big\|--d 256 --layers 6 --ff 1024 --heads 8\n' \| bash … |
| `run_seqarm.sh` | The sequence Transformer runs named in $1 (comma separated) as pipelines of their own, blended with the stackers at the question level. |
| `run_seqside.sh` | Clean one-side sequence channels: the token Transformer fed only the opponent's (or only the target's) moves, fixed-symmetry tokens, 5 folds; then as question-level channels next to the GBM opponent channel. |
| `run_style.sh` | Hand-crafted style features (experiments/style_feats.py) added to the C3 pipeline 0 (PLAN 2026-11-07): full stacker + opponent stacker on the augmented tables (data_proc/exp/sty/*.pkl, +54 columns t_sty_* / o_sty_*), then the big … |
| `run_sym.sh` | Rich one-side stackers on the symmetric tables (experiments/build_sym.sh), then their value as question-level channels. |
| `run_twochan.sh` | Two evidence channels: per-game stackers on target-side features only and on opponent-side features only (plus handicap, colour, length), so the question level can weight them by the number of games (the opponent channel has half … |
| `run_xch.sh` | E20 (2026-11-11): question models with extra first-level evidence channels (experiments/run_channels.sh). Usage: run_xch.sh GROUP TAG MODE REF "chan chan ..." e.g. run_xch.sh C3 ph e C3 "open0 mid0 end0" -> caches *_xph*; base … |
| `same_player_check.py` | Are the games of a test question really from ONE player? Label-free check: the spread of per-game features inside a question. Games of one player share a persistent offset, so their within-question variance is smaller than for … |
| `samecolor.py` | Test questions hold games of ONE colour only (tests/README: 同一題內所有棋譜固定同一執色); our simulated and training questions mix colours. Evaluation questions here: 5+ games of one colour of one player. Question GBMs trained on (a) … |
| `sd_cmp.py` | E16 self-distillation (player-level label refinement) comparison, 2026-11-08 (user request). Reads the harness caches of C3 pipeline 0, mode e (15,648 questions): base GBM / set / mt0 families and the QLOSS=sd set families … |
| `sdinfo_cmp.py` | 2026-11-11: self-distilled set family (E16, alpha 0.5) on top of the info features (E25), single-colour evaluation questions; d1q form (GBM .5 + set .5). Versions of the set family: info (tag x<XTAG>), info + self-distillation … |
| `se_q.py` | Does the SE network add information beyond the current stacker? Same questions as agg_q2 (seed), question-level LightGBM (5 models averaged, fold-crossed over players) with and without question-level SE statistics. python … |
| `search_eval.py` | Do features from a real KataGo search (32 visits per position) carry information beyond the raw-NN stacker? Validation-player games only. Residual test: LightGBM boosted on top of the stacker's out-of-fold log-probabilities … |
| `second_level.py` | Question-level model variants on the same simulated questions, paired against the current GBM5 (multiclass). python experiments/second_level.py SEED [cvdir] Arms: ordinal decomposition (9 binary y>k models), stronger … |
| `second_nset.py` | Second level trained on test-like question sizes (5/10/15/20 games) versus the current uniform 1..20, and the average of both (both). Questions scored: sizes drawn from {5,10,15,20} (clipped to the player's games), same players as … |
| `select_round_c.py` | Games for KataGo round C: bring every player up to 10, then 15, then 20 analysed games (random symmetry), never re-analysing the A/B games. One pickle per stage (data_proc/exp/keysC1.pkl .. keysC3.pkl, column key) so a stopped … |
| `select_round_d.py` | Games for KataGo round D: every player brought to 30, then 40 analysed games (random symmetry), never re-analysing the A/B/C games. Round C (20 per player) gave +0.009 / +0.010 for a pipeline on its own, log-loss -0.03; the curve … |
| `seq_as_arm.py` | The move-sequence Transformer as a pipeline of its own: its out-of-fold per-game outputs (runs/<name>/oof.npz) written in the layout of a stack_cv.py run (runs/cv_SEQ_<name>/oof.npz with probs in the key order of runs/cv_ABa0_v5 … |
| `seq_test_check.py` | Label-free sanity check of a move-sequence Transformer (src/seq_train.py fold models) on the TEST games: per-game confidence and class histogram on test games against the held-out training fold, and agreement of its question … |
| `side_model.py` | Side-symmetric per-game strength model. The symmetric tables (AICUP_SYM_OPP=1) describe the target side and the opponent side with the same features; one LightGBM is trained on both views of every game (target view and opponent … |
| `style_feats.py` | Hand-crafted style features per game, for both sides (t_sty_* = the target player, o_sty_* = the opponent), replayed from the packed move store (data_proc/v11: moves.npy, games.npz, cap_move.npy, cap_pt.npy). No engine. PLAN … |
| `style_nbr.py` | 2026-11-11 (user: "pseudo labels or self-supervised?"): does a label-free STYLE representation carry the part of the error that the question models cannot see, i.e. do players with a similar style share the same label-vs-play … |
| `swap_evidence.py` | E17: first-level class probabilities of the role-swapped rows (experiments/swap_table.py). The stacker RUN (trained on ordinary rows, no CNN features) scores every swapped row with the model of the labelled player's own fold, so … |
| `swap_table.py` | E17 (2026-11-11): per-game feature tables from the OPPONENT's point of view ("role swap"). Every row of data_proc/kata_games<T>.pkl is rebuilt from the same KataGo shard with the colour flipped, so t_* / topen_* ... describe the … |
| `test_lambda.py` | One-parameter estimate of the test class prior: pi_lambda proportional to natural^lambda (lambda = 1: players-per-class prior of the training questions, lambda = 0: balanced). Marginal likelihood of the question posteriors under … |
| `test_links.py` | Do several test questions come from the same player? Opening fingerprints (experiments/fp.py) of each question, cosine similarity between questions of the same file and colour. Calibration on training players: 400 pseudo-questions … |
| `test_prior.py` | Label distribution of the test questions without labels (black-box shift estimation, Lipton et al. 2018): the confusion matrix P(predicted \| true) from the simulated questions (5 all-moves pipelines averaged, natural prior … |
| `twin_detect.py` | Stronger same-player detector for pairs of questions (PLAN 2026-11-07): are any two of the 800 test questions the same player? A question = its games' per-game feature vectors (the 469 KataGo-derived columns shared by the training … |
| `twochan.py` | Two-channel question level: next to the evidence of the full per-game stacker (runs/cv_ABa0_v5), the pooled evidence of a target-only stacker (runs/cv_ABt) and of an opponent-only stacker (runs/cv_ABo), each as mean / sum / spread … |
| `twochan2.py` | Question level with extra evidence channels (per-game stackers on one side's features, see experiments/twochan.py): base = full evidence of runs/cv_ABa0_v5; each named channel adds mean / sum / spread of its evidence over the … |
| `xch_cmp.py` | E20 comparison (2026-11-11): question models with extra first-level evidence channels (XCH / XTAG of experiments/qset_big.py) against the same models without, on one harness evaluation. Forms: every family alone, the d1qm form … |
