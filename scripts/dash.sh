#!/bin/bash
# Refresh runs/STATUS.md + runs/dashboard.png every 2 minutes (tmux window "dash"). View: open runs/STATUS.md in VS Code, Ctrl+Shift+V.
cd "$(dirname "$0")/.."
if [ "${1:-}" = "--loop" ]; then
  while true; do ${PYTHON:-python} -I src/dashboard.py > /dev/null 2>&1; sleep 120; done
else
  tmux has-session -t aicup 2>/dev/null || tmux new-session -d -s aicup -n shell -c "$PWD"
  tmux list-windows -t aicup -F '#W' | grep -qx dash || tmux new-window -d -t aicup -n dash -c "$PWD" "scripts/dash.sh --loop"
  ${PYTHON:-python} -I src/dashboard.py
fi
