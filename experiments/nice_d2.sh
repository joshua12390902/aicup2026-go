#!/bin/bash
# Everything on this machine is CPU-bound (14 cores): give the round-D1 rebuild (chain_dx_sub.sh D1 + chain_dx_qset.sh D1) the CPU by lowering the
# priority of the round-D2 KataGo and its feeder while those chains run; KataGo then uses whatever is left over.
# NOTE (2026-11-06): the restore at the end does NOT work without CAP_SYS_NICE ( renice to a lower value is refused), so the
# lowered priority is permanent for the life of the process. Use this only for jobs that may stay at low priority.
#   bash experiments/nice_d2.sh [marker=D1QSET_DONE] [file=runs/chain_dx_qset_D1.out] [pattern='keysD2.pkl']
M=${1:-D1QSET_DONE}; F=${2:-runs/chain_dx_qset_D1.out}; PAT=${3:-keysD2.pkl}; cd "$(dirname "$0")/.."
until pgrep -f "keys data_proc/exp/$PAT" > /dev/null; do sleep 30; done; sleep 90
ren() { for p in $(pgrep -f "keys data_proc/exp/$PAT") $(pgrep -x katago); do for t in /proc/$p/task/*; do renice -n $1 -p ${t##*/} > /dev/null 2>&1; done; done; }
ren 15; date; echo "NICED ($PAT)"
until grep -q "$M" $F 2>/dev/null; do ren 15; sleep 120; done
ren 0; date; echo "RESTORE ATTEMPTED (refused without CAP_SYS_NICE; check ps -o ni)"
