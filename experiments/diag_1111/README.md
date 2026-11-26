# Diagnostics of 2026-11-11 (evening): noise decomposition (E23), gate experiments (G1, G2), handicap-1 direction

Read-only scripts on the cached out-of-fold tables (`runs/cv_AB*`, `data_proc/exp/qbig/`). Run from the repository root with
`OMP_NUM_THREADS=6 python -I experiments/diag_1111/<script>.py`. `harness_q.py` rebuilds the evaluation questions of
`experiments/qset_big.py` (verified against the cached question files) and loads the cached question posteriors.

| script | what it measures (PLAN 2026-11-11 19:05 / 19:40) |
|---|---|
| `len_var.py` | single-game accuracy and within-player variance of raw strength statistics against the number of moves |
| `stk_var.py` | variance components of the stackers' per-game evidence in class units: player offset, game level, move level |
| `shared.py`, `shared2.py` | co-variation of the target-only and the opponent-only evidence inside a game (by activity, class, length; raw statistics) |
| `ctx_probe.py`, `ctx2.py` | can the game-level part be predicted from the game's own context (label-free target)? question-level read-out |
| `drift.py`, `autocorr.py` | no time structure along the file order of a player's games |
| `strat.py` | where the offline gain of the multi-task family comes from (strata of the win record) |
| `plda_gate.py` | G1: size-aware Gaussian back-end on raw question means (speaker-recognition style) |
| `resid_screen.py` | G2: can raw question features predict the residual of the blend? |
| `hd1dir.py` | the per-game stackers are biased by the direction of handicap-1 games; residual of the blend by signed handicap-1 share |
