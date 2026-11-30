#!/usr/bin/env bash
# Keep the local teacher server up: restart it if it exits (e.g. CUDA launch timeout from the display
# watchdog on a GPU that also drives the desktop). Clients retry for ~5 min and jobs are resumable.
# Stop with: kill <pid of this script>  (then the server)
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=${LOG:-outputs/logs/vllm_teacher.log}
n=0
trap 'kill $child 2>/dev/null; exit 0' TERM INT
while true; do
  n=$((n+1)); echo "[supervisor] start #$n $(date)" >> outputs/logs/vllm_supervisor.log
  scripts/serve_teacher.sh >> "$LOG" 2>&1 &
  child=$!
  wait $child
  echo "[supervisor] server exited (code $?) $(date)" >> outputs/logs/vllm_supervisor.log
  sleep 10
done
