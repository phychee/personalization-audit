#!/usr/bin/env bash
# Launch a long job in a detached tmux session that outlives the SSH connection, log it to a
# file, and optionally stop the pod when the job ends.
#
#   infra/launch.sh <name> <command...>                 # keep pod running afterwards
#   STOP_POD=1 infra/launch.sh <name> <command...>      # stop pod when the job ends
#
# Progress:  tmux attach -t <name>  |  tail -f logs/<name>.log  |  the run's W&B page
set -euo pipefail
name="$1"; shift
mkdir -p logs
set -a; [ -f .env ] && source <(tr -d '\r' < .env); set +a   # tolerate Windows line endings
cmd="{ $*; } 2>&1 | tee logs/${name}.log"   # braces: a ';' chain is logged whole, not just its last command
if [ "${STOP_POD:-0}" = "1" ]; then
  cmd="$cmd; sleep 60; runpodctl stop pod \$RUNPOD_POD_ID"
fi
tmux new-session -d -s "$name" "source .venv/bin/activate && $cmd"
echo "started tmux session '$name' -> logs/${name}.log"
