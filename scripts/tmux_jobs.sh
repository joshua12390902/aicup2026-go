#!/bin/bash
# Long jobs in tmux session "aicup" (attach: tmux attach -t aicup). tmux survives a dropped connection, NOT a machine restart: then simply run this script again,
# every job below resumes or skips what is finished. Usage: scripts/tmux_jobs.sh [window ...]   (default: mem fix search fixchain)
cd "$(dirname "$0")/.."; export AICUP_PROC=$PWD/data_proc/v11 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; PY=${PYTHON:-python}
T="data_proc/kata_gamesAx.pkl data_proc/kata_gamesB_valx.pkl data_proc/kata_gamesB_trx.pkl"; CV5="data_proc/cnn_logits_v5_A.npz data_proc/cnn_logits_v5_B_val.npz data_proc/cnn_logits_v5_B_tr.npz"
cmd() { case $1 in
  mem)   echo 'while true; do echo "$(date +%m-%d_%H:%M:%S) $(( $(cat /sys/fs/cgroup/memory.current) / 1073741824 )) GiB  gpu $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)" | tee -a logs/mem.log; sleep 60; done';;
  se)    echo "$PY -I src/se_features.py --keys data_proc/kata_gamesA.pkl data_proc/kata_gamesB_val.pkl data_proc/kata_gamesB_tr.pkl --out data_proc/se_infty --workers 8 --batch 2048 2>&1 | tee -a runs/se_infty.out";;
  noise) echo "experiments/noise_run.sh 2>&1 | tee runs/noise.out";;
  cvx)   echo "[ -f runs/cv_ABx_v5/meta.json ] || $PY -I src/stack_cv.py --name ABx_v5 --table $T --cnn $CV5 --threads 6 2>&1 | tee runs/cv_ABx_v5.out";;
  fix)   echo "$PY -I src/kata_features.py --keys data_proc/exp/keys_all.pkl --cfg an_fixed.cfg --skip-done --profiles rank_15k rank_8k rank_6k rank_4k rank_3k rank_2k rank_1k rank_1d rank_3d rank_5d rank_7d --out data_proc/kataF 2>/dev/null | tee -a runs/kataF.out; echo FIX_EXTRACT_DONE | tee -a runs/kataF.out";;
  search) echo "$PY -I src/kata_search.py --keys data_proc/exp/keys_valA.pkl --visits 32 --window 24 --out data_proc/exp/search32 2>&1 | tee -a runs/search32.out; echo SEARCH_DONE | tee -a runs/search32.out";;
  fixchain) echo "experiments/chain_fix.sh 2>&1 | tee -a runs/chain_fix.out";;
  v6)    echo "GPU_FRAC=0.75 $PY -I src/train.py --name v6_policy --resume runs/v6_policy/last.pt --ch 192 --blocks 16 --epochs 40 --steps 2000 --bags 32 --games-min 1 --games-max 4 --moves 12 --use-opp --libs --ema 0.9995 --workers 12 --lr 5e-4 --policy-w 1 2>&1 | tee -a runs/v6_policy.out";;
esac; }
tmux has-session -t aicup 2>/dev/null || tmux new-session -d -s aicup -n shell -c "$PWD"
for w in ${@:-mem fix search fixchain}; do
  if tmux list-windows -t aicup -F '#W' | grep -qx "$w"; then echo "window $w already exists"; continue; fi
  tmux new-window -t aicup -n "$w" -c "$PWD" "$(cmd $w); echo FINISHED; exec bash"
done
tmux list-windows -t aicup -F '#W: #{pane_current_command}'
