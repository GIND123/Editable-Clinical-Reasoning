#!/usr/bin/env bash
# Second GPU queue (23 Dec 2026), after scripts/ops/queue_claim_a_cot_sft.sh: judge every new public prediction with
# the teacher (diagnosis equivalence), then write all reports. Idempotent: markers in outputs/logs/queue_23dec/.
#
#   WAIT_PIDS="<pid of the first queue>" bash scripts/ops/queue_judge_and_report.sh > outputs/logs/queue_23dec_judge.log 2>&1
#
# The teacher (31 GB of FP8 weights) shares the GPU with another user's job, so about 10 GB of weights are
# offloaded to CPU memory; judging uses short prompts and 20-token answers, so this is slow but adequate.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
Q="$ROOT/outputs/logs/queue_23dec"; mkdir -p "$Q"
log() { echo "[judge-queue $(date '+%F %T')] $*"; }
done_() { date '+%F %T' > "$Q/$1.done"; log "done: $1"; }
is_done() { [ -f "$Q/$1.done" ]; }
port_up() { curl -s -m 3 "http://127.0.0.1:$1/health" >/dev/null 2>&1; }
wait_port() { for _ in $(seq 1 240); do port_up "$1" && return 0; sleep 10; done; return 1; }
stop_pid() {
  local pid="$1"; [ -z "$pid" ] && return 0
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || return 0; sleep 2; done
  kill -9 "$pid" 2>/dev/null || true
}

for p in ${WAIT_PIDS:-}; do
  while kill -0 "$p" 2>/dev/null; do sleep 60; done
done
is_done 08_cot_sft_drafted || { log "first queue did not finish (no 08_cot_sft_drafted marker); stopping"; exit 1; }

CONFIGS="public_eval_seeded public_eval_fairness public_eval_staged public_eval_cot_sft"
if ! is_done 10_judged; then
  # 9. free the GPU of this session's student server and start the teacher with CPU offload
  for pid in $(pgrep -f "vllm serve Qwen/Qwen3-4B" || true); do stop_pid "$pid"; done
  sleep 20
  if ! port_up 8011; then
    MAX_LEN=2048 GPU_UTIL="${TEACHER_UTIL:-0.50}" PREFIX_CACHE=" " \
      EXTRA_ARGS="--cpu-offload-gb ${OFFLOAD_GB:-10} --enforce-eager --max-num-seqs 64" \
      setsid bash scripts/serve_teacher.sh > outputs/logs/teacher_8011_judge.log 2>&1 < /dev/null &
    wait_port 8011 || { log "teacher did not come up; see outputs/logs/teacher_8011_judge.log"; exit 1; }
  fi
  is_done 09_teacher_up || done_ 09_teacher_up
  # 10. judge every configuration (each scores its drafts, then judges only pairs not in judge_cache.jsonl)
  for c in $CONFIGS; do
    is_done "10_judge_$c" && continue
    .venv/bin/clinblueprint evaluate-public --config "configs/eval/$c.yaml" --set phase=judge \
      > "outputs/logs/judge_$c.log" 2>&1 && done_ "10_judge_$c" || { log "judging $c failed"; exit 1; }
  done
  done_ 10_judged
  for pid in $(pgrep -f "vllm serve Qwen/Qwen3.8-27B" || true); do stop_pid "$pid"; done
fi

# 11. reports (CPU)
if ! is_done 11_reports; then
  for c in $CONFIGS; do
    .venv/bin/clinblueprint evaluate-public --config "configs/eval/$c.yaml" --set phase=report \
      > "outputs/logs/report_$c.log" 2>&1 || { log "report $c failed"; exit 1; }
  done
  .venv/bin/python scripts/analysis/fairness_swaps.py report > outputs/logs/report_fairness_swaps.log 2>&1 || exit 1
  .venv/bin/python scripts/analysis/staged_disclosure.py report > outputs/logs/report_staged_disclosure.log 2>&1 || exit 1
  .venv/bin/python scripts/analysis/readout_variants.py > outputs/logs/report_readout_variants.log 2>&1 || exit 1
  .venv/bin/python scripts/analysis/readout_calibration.py --systems clinblueprint base_graph clinblueprint_v0_2_link \
    clinblueprint_seeded base_graph_seeded > outputs/logs/report_readout_calibration.log 2>&1 || exit 1
  done_ 11_reports
fi
log "judge-and-report queue complete"
