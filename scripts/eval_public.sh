#!/usr/bin/env bash
# Held-out evaluation of the public adapter (configs/eval/public_eval.yaml):
#   student server (Qwen3-4B + LoRA) -> draft -> teacher server -> judge -> report (incl. clinical scorecard A4)
# Usage: bash scripts/eval_public.sh [--wait-for-training]
#        CONFIG=configs/eval/direct_eval_v0_1.yaml bash scripts/eval_public.sh   (hospital notes, local only)
set -uo pipefail
cd "$(dirname "$0")/.."
CONFIG=${CONFIG:-configs/eval/public_eval.yaml}
log() { echo "[eval] $* $(date)"; }
wait_health() { for i in $(seq 1 120); do curl -s -o /dev/null -w "%{http_code}" --max-time 3 "$1/health" 2>/dev/null | grep -q 200 && return 0; sleep 5; done; return 1; }
gpu_free() { for i in $(seq 1 60); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "${u:-99999}" -lt 2000 ] && return 0; sleep 5; done; return 1; }

if [ "${1:-}" = "--wait-for-training" ]; then
  until grep -q "SFT exited with code" outputs/logs/handoff.log 2>/dev/null || grep -q "not training" outputs/logs/handoff.log 2>/dev/null; do sleep 60; done
  grep -q "SFT exited with code 0" outputs/logs/handoff.log || { log "training did not succeed; skipping evaluation"; exit 1; }
fi
[ -f outputs/sft/public_qwen3_4b_v0_1/adapter/adapter_config.json ] || { log "no adapter"; exit 1; }
gpu_free || { log "GPU busy"; exit 1; }

log "student server"
scripts/serve_student.sh > outputs/logs/vllm_student.log 2>&1 &
SPID=$!
wait_health http://127.0.0.1:8012 || { log "student server failed"; kill $SPID; exit 1; }
.venv/bin/clinblueprint evaluate-public --config "$CONFIG" --set phase=draft > outputs/logs/eval_draft.log 2>&1
log "draft done (exit $?)"
pkill -f "bin/vllm serve Qwen/Qwen3-4B"; wait $SPID 2>/dev/null; gpu_free

log "teacher server for judging"
SPEC='{"method":"mtp","num_speculative_tokens":1}' PREFIX_CACHE="--no-enable-prefix-caching" GPU_UTIL=0.95 BATCHED_TOKENS=4096 \
  scripts/serve_teacher_supervised.sh > /dev/null 2>&1 &
TPID=$!
wait_health http://127.0.0.1:8011 || { log "teacher server failed"; kill $TPID; exit 1; }
.venv/bin/clinblueprint evaluate-public --config "$CONFIG" --set phase=judge > outputs/logs/eval_judge.log 2>&1
log "judge done (exit $?)"
kill $TPID; sleep 2; pkill -f "bin/vllm serve Qwen/Qwen3.8-27B-FP8"; gpu_free

.venv/bin/clinblueprint evaluate-public --config "$CONFIG" --set phase=report > outputs/logs/eval_report.log 2>&1
log "report done (exit $?)"
