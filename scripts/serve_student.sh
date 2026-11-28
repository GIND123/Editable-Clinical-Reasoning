#!/usr/bin/env bash
# Local student server for evaluation: Qwen3-4B (pinned) + the ClinBlueprint LoRA adapter, localhost only.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
ADAPTER=${ADAPTER:-outputs/sft/public_qwen3_4b_v0_1/adapter}
exec .venv-serve/bin/vllm serve Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --served-model-name base --host 127.0.0.1 --port "${PORT:-8012}" \
  --enable-lora --lora-modules "clinblueprint=${ADAPTER}" --max-lora-rank 32 \
  --max-model-len 16384 --gpu-memory-utilization "${GPU_UTIL:-0.90}" --max-num-seqs 128
