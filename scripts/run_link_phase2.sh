#!/usr/bin/env bash
# F18 (trained link step) on Qwen3-4B and MedGemma 2 4B, then every Claim A and accuracy evaluation.
# One GPU, local only: each stage starts the server it needs and stops it before the next stage.
# Every stage is resumable: trained adapters, scored SCT systems and drafted cases are skipped.
#   NVML_COMPAT=<dir with matching libnvidia-ml.so.1>  (only if nvidia-smi reports a driver/library mismatch)
#   bash scripts/run_link_phase2.sh [stages]          stages default: judge0 train_qwen eval_qwen train_mg2 eval_mg2 judge
#   F18 v2 (15 Dec):  bash scripts/run_link_phase2.sh train_qwen_v2 eval_qwen_v2 train_mg2_v2 eval_mg2_v2 judge
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# fragmentation, not size, ran MedGemma 2 out of memory at step ~460 on 14 Dec (262k-token vocabulary logits)
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
# expandable segments make PyTorch initialise NVML, so training needs the compat library as the servers do
if [[ -n "${NVML_COMPAT:-}" ]]; then export LD_LIBRARY_PATH="${NVML_COMPAT}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
LOG=outputs/logs
mkdir -p "$LOG"
CB=.venv/bin/clinblueprint
STAGES=${*:-judge0 train_qwen eval_qwen train_mg2 eval_mg2 judge}
QWEN_LINK=outputs/sft/public_qwen3_4b_v0_2_link/adapter
MG2_LINK=outputs/sft/public_medgemma2_e4b_v0_2_link/adapter
QWEN_V2=outputs/sft/public_qwen3_4b_f18v2/adapter
MG2_V2=outputs/sft/public_medgemma2_e4b_f18v2/adapter

log() { echo "[$(date '+%F %T')] $*"; }
stop() { pkill -f "$1" 2>/dev/null || true; while pgrep -f "$1" >/dev/null; do sleep 2; done; sleep 5; }
stop_all() { stop "vllm serve Qwen/Qwen3-4B"; stop "vllm serve google/medgemma-2-E4B-it"; stop "vllm serve Qwen/Qwen3.8-27B-FP8"; }
trap stop_all EXIT
serve() {  # serve <script> <port> <pattern> <log> [env...]
  local script=$1 port=$2 pat=$3 out=$4; shift 4
  env "$@" bash "$script" > "$out" 2>&1 &
  until curl -sf -m 3 "http://127.0.0.1:${port}/health" >/dev/null; do
    sleep 5
    pgrep -f "$pat" >/dev/null || { log "server $pat died; see $out"; tail -20 "$out"; return 1; }
  done
  log "server $pat ready"
}
judge_report() {  # judge + report for one evaluate-public config
  $CB evaluate-public --config "$1" --set phase=judge > "$LOG/judge.$(basename "$1" .yaml).log" 2>&1
  $CB evaluate-public --config "$1" --set phase=report > "$LOG/report.$(basename "$1" .yaml).log" 2>&1
}
train_resumable() {  # train_resumable <config> <adapter dir> <log>: skip if trained, resume from the latest checkpoint
  local cfg=$1 adapter=$2 out=$3 last
  [[ -f $adapter/adapter_config.json ]] && { log "skip: $adapter exists"; return 0; }
  local resume=()
  last=$(ls -d "$(dirname "$adapter")"/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
  [[ -n $last ]] && { resume=(--set "train.resume_from_checkpoint=$last"); log "resume from $last"; }
  $CB train-sft --config "$cfg" "${resume[@]}" > "$out" 2>&1 || { log "training failed; see $out"; return 1; }
}
hier() {
  .venv/bin/python scripts/analysis/direct_hierarchical.py --eval-dirs outputs/eval/direct_v0_1 outputs/eval/direct_medgemma2 \
    --reference base_cot > "$LOG/direct_hierarchical.log" 2>&1
}

for stage in $STAGES; do
  log "stage $stage"
  case $stage in
    judge0)   # MedGemma 2 untuned on DiReCT + F9 on everything drafted so far
      serve scripts/serve_teacher.sh 8011 "vllm serve Qwen/Qwen3.8-27B-FP8" "$LOG/serve_teacher.log" NVML_COMPAT="${NVML_COMPAT:-}"
      judge_report configs/eval/direct_eval_medgemma2.yaml
      hier
      stop "vllm serve Qwen/Qwen3.8-27B-FP8" ;;
    train_qwen)
      [[ -f $QWEN_LINK/adapter_config.json ]] && { log "skip: $QWEN_LINK exists"; continue; }
      $CB train-sft --config configs/train/sft_public_qwen3_4b_link.yaml > "$LOG/sft_qwen3_4b_link.log" 2>&1 ;;
    eval_qwen)
      serve scripts/serve_student.sh 8012 "vllm serve Qwen/Qwen3-4B" "$LOG/serve_student.log" \
        NVML_COMPAT="${NVML_COMPAT:-}" EXTRA_LORA="cb_v0_2_link=$QWEN_LINK"
      $CB evaluate-sct --config configs/eval/sct_er_reason_v0_1.yaml > "$LOG/sct_er_reason_qwen.log" 2>&1
      $CB evaluate-sct --config configs/eval/sct_bench_public_v0_1.yaml > "$LOG/sct_bench_public_qwen.log" 2>&1
      $CB evaluate-public --config configs/eval/direct_eval_v0_1.yaml --set phase=draft > "$LOG/direct_v0_1_draft.log" 2>&1
      $CB evaluate-public --config configs/eval/public_eval.yaml --set phase=draft > "$LOG/public_v0_1_draft.log" 2>&1
      stop "vllm serve Qwen/Qwen3-4B" ;;
    train_mg2)
      [[ -f $MG2_LINK/adapter_config.json ]] && { log "skip: $MG2_LINK exists"; continue; }
      RESUME=()  # resume an interrupted run from its latest checkpoint (same data order and RNG state)
      last=$(ls -d "$(dirname "$MG2_LINK")"/checkpoint-* 2>/dev/null | sort -V | tail -1 || true)
      [[ -n $last ]] && { RESUME=(--set "train.resume_from_checkpoint=$last"); log "resume from $last"; }
      $CB train-sft --config configs/train/sft_public_medgemma2_e4b_link.yaml "${RESUME[@]}" > "$LOG/sft_medgemma2_link.log" 2>&1 \
        || log "MedGemma 2 training failed; see $LOG/sft_medgemma2_link.log" ;;
    eval_mg2)
      [[ -f $MG2_LINK/adapter_config.json ]] || { log "skip: no MedGemma 2 adapter"; continue; }
      if ! serve scripts/serve_medgemma2.sh 8013 "vllm serve google/medgemma-2-E4B-it" "$LOG/serve_medgemma2.log" \
        NVML_COMPAT="${NVML_COMPAT:-}" ADAPTER="$MG2_LINK"; then
        log "MedGemma 2 server with the adapter failed; skipping its evaluation"; stop "vllm serve google/medgemma-2-E4B-it"; continue
      fi
      $CB evaluate-sct --config configs/eval/sct_er_reason_medgemma2.yaml > "$LOG/sct_er_reason_mg2.log" 2>&1
      $CB evaluate-sct --config configs/eval/sct_bench_public_medgemma2.yaml > "$LOG/sct_bench_public_mg2.log" 2>&1
      $CB evaluate-public --config configs/eval/direct_eval_medgemma2.yaml --set phase=draft > "$LOG/direct_mg2_draft.log" 2>&1
      stop "vllm serve google/medgemma-2-E4B-it" ;;
    judge)
      serve scripts/serve_teacher.sh 8011 "vllm serve Qwen/Qwen3.8-27B-FP8" "$LOG/serve_teacher.log" NVML_COMPAT="${NVML_COMPAT:-}"
      judge_report configs/eval/direct_eval_v0_1.yaml
      judge_report configs/eval/direct_eval_medgemma2.yaml
      judge_report configs/eval/public_eval.yaml
      hier
      stop "vllm serve Qwen/Qwen3.8-27B-FP8" ;;
    train_qwen_v2)
      train_resumable configs/train/sft_public_qwen3_4b_link_v2.yaml "$QWEN_V2" "$LOG/sft_qwen3_4b_f18v2.log" || true ;;
    eval_qwen_v2)
      [[ -f $QWEN_V2/adapter_config.json ]] || { log "skip: no Qwen F18 v2 adapter"; continue; }
      serve scripts/serve_student.sh 8012 "vllm serve Qwen/Qwen3-4B" "$LOG/serve_student.log" \
        NVML_COMPAT="${NVML_COMPAT:-}" EXTRA_LORA="cb_v0_2_link=$QWEN_LINK cb_f18v2=$QWEN_V2"
      $CB evaluate-sct --config configs/eval/sct_er_reason_v0_1.yaml > "$LOG/sct_er_reason_qwen_v2.log" 2>&1
      $CB evaluate-sct --config configs/eval/sct_bench_public_v0_1.yaml > "$LOG/sct_bench_public_qwen_v2.log" 2>&1
      $CB evaluate-public --config configs/eval/direct_eval_v0_1.yaml --set phase=draft > "$LOG/direct_v0_1_draft_v2.log" 2>&1
      stop "vllm serve Qwen/Qwen3-4B" ;;
    train_mg2_v2)
      train_resumable configs/train/sft_public_medgemma2_e4b_link_v2.yaml "$MG2_V2" "$LOG/sft_medgemma2_f18v2.log" || true ;;
    eval_mg2_v2)
      [[ -f $MG2_V2/adapter_config.json ]] || { log "skip: no MedGemma 2 F18 v2 adapter"; continue; }
      if ! serve scripts/serve_medgemma2.sh 8013 "vllm serve google/medgemma-2-E4B-it" "$LOG/serve_medgemma2.log" \
        NVML_COMPAT="${NVML_COMPAT:-}" ADAPTER="$MG2_LINK" EXTRA_LORA="mg2_f18v2=$MG2_V2"; then
        log "MedGemma 2 server with the adapters failed; skipping its evaluation"; stop "vllm serve google/medgemma-2-E4B-it"; continue
      fi
      $CB evaluate-sct --config configs/eval/sct_er_reason_medgemma2.yaml > "$LOG/sct_er_reason_mg2_v2.log" 2>&1
      $CB evaluate-sct --config configs/eval/sct_bench_public_medgemma2.yaml > "$LOG/sct_bench_public_mg2_v2.log" 2>&1
      $CB evaluate-public --config configs/eval/direct_eval_medgemma2.yaml --set phase=draft > "$LOG/direct_mg2_draft_v2.log" 2>&1
      stop "vllm serve google/medgemma-2-E4B-it" ;;
    *) log "unknown stage $stage"; exit 2 ;;
  esac
  log "stage $stage done"
done
log "all stages done"
