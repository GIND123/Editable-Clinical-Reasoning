#!/usr/bin/env bash
# GPU queue after the student-server jobs (23 Dec 2026): the pre-registered Claim A replication on Qwen3-8B, then
# the matched-data CoT-SFT baseline, trained and drafted. Idempotent: every step writes a marker in
# outputs/logs/queue_23dec/ and is skipped when its marker exists, so re-running never repeats finished work.
#
#   WAIT_PIDS="<pid> <pid>" bash scripts/ops/queue_claim_a_cot_sft.sh > outputs/logs/queue_23dec.log 2>&1
#
# The GPU is shared: only servers this queue starts are stopped (by PID), never another user's job.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
WT="$ROOT/.prereg_worktree"                 # detached at tag prereg-claim-a-v1 (frozen code)
Q="$ROOT/outputs/logs/queue_23dec"; mkdir -p "$Q"
log() { echo "[queue $(date '+%F %T')] $*"; }
done_() { date '+%F %T' > "$Q/$1.done"; log "done: $1"; }
is_done() { [ -f "$Q/$1.done" ]; }
port_up() { curl -s -m 3 "http://127.0.0.1:$1/health" >/dev/null 2>&1; }
wait_port() { for _ in $(seq 1 180); do port_up "$1" && return 0; sleep 10; done; return 1; }
stop_pid() {  # SIGTERM a server this queue (or this session) started, then wait for it to exit
  local pid="$1"; [ -z "$pid" ] && return 0
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$pid" 2>/dev/null || return 0; sleep 2; done
  kill -9 "$pid" 2>/dev/null || true
}
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1; }

# 0. wait for the student-server jobs (seeded/fairness/staged drafting chain and ClinEdit)
for p in ${WAIT_PIDS:-}; do
  while kill -0 "$p" 2>/dev/null; do sleep 60; done
done
log "student jobs finished"

# 1. stop the student server (started by this session: vllm serve Qwen/Qwen3-4B on port 8012)
if ! is_done 01_student_stopped; then
  for pid in $(pgrep -f "vllm serve Qwen/Qwen3-4B" || true); do stop_pid "$pid"; done
  sleep 20; log "GPU free MiB: $(free_mib)"; done_ 01_student_stopped
fi

# 2-5. Claim A replication from the frozen worktree
if ! is_done 05_q8_stopped; then
  if ! port_up 8014; then
    (cd "$WT" && GPU_UTIL="${Q8_UTIL:-0.47}" MAX_SEQS=32 exec bash scripts/serve_qwen8b.sh) \
      > "$ROOT/outputs/logs/qwen8b_8014.log" 2>&1 &
    wait_port 8014 || { log "Qwen3-8B server did not come up; see outputs/logs/qwen8b_8014.log"; exit 1; }
  fi
  is_done 02_q8_up || done_ 02_q8_up
  export PYTHONPATH="$WT/src"
  log "frozen code: $("$ROOT/.venv/bin/python" -c 'import clinblueprint; print(clinblueprint.__file__)')"
  for cfgname in sct_er_reason_qwen3_8b sct_bench_public_qwen3_8b; do
    step="03_${cfgname}"
    if ! is_done "$step"; then
      (cd "$WT" && "$ROOT/.venv/bin/clinblueprint" evaluate-sct --config "configs/eval/${cfgname}.yaml") \
        > "$ROOT/outputs/logs/${cfgname}.log" 2>&1 && done_ "$step" || { log "$cfgname failed"; exit 1; }
    fi
  done
  unset PYTHONPATH
  for pid in $(pgrep -f "vllm serve Qwen/Qwen3-8B" || true); do stop_pid "$pid"; done
  sleep 20; done_ 05_q8_stopped
fi

# 6. matched-data CoT-SFT baseline (current code, not the frozen worktree)
if ! is_done 06_cot_sft_trained; then
  log "GPU free MiB before training: $(free_mib)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/clinblueprint train-cot-sft \
    --config configs/train/cot_sft_public_qwen3_4b.yaml > outputs/logs/cot_sft_public.log 2>&1 \
    && [ -f outputs/cot_sft/public_qwen3_4b_v0_1_matched/adapter/adapter_config.json ] \
    && done_ 06_cot_sft_trained || { log "CoT-SFT training failed; see outputs/logs/cot_sft_public.log"; exit 1; }
fi

# 7-8. student server with every adapter, then draft the CoT-SFT baseline on the public test sets
if ! port_up 8012; then
  GPU_UTIL="${STUDENT_UTIL:-0.40}" EXTRA_LORA="cb_v0_2_link=outputs/sft/public_qwen3_4b_v0_2_link/adapter cb_f18v2=outputs/sft/public_qwen3_4b_f18v2/adapter cot_sft=outputs/cot_sft/public_qwen3_4b_v0_1_matched/adapter" \
    setsid bash scripts/serve_student.sh > outputs/logs/student_8012_cot.log 2>&1 < /dev/null &
  wait_port 8012 || { log "student server did not come up"; exit 1; }
fi
is_done 07_student_cot_up || done_ 07_student_cot_up
if ! is_done 08_cot_sft_drafted; then
  .venv/bin/clinblueprint evaluate-public --config configs/eval/public_eval_cot_sft.yaml --set phase=draft \
    > outputs/logs/public_cot_sft_draft.log 2>&1 && done_ 08_cot_sft_drafted || { log "CoT-SFT drafting failed"; exit 1; }
fi
log "queue complete (student server left up on 8012 for follow-up runs)"
