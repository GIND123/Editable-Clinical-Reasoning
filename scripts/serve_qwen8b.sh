#!/usr/bin/env bash
# Held-out model for the Claim A replication (docs/PREREG_CLAIM_A.md): Qwen3-8B, untuned, bf16, localhost only.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
exec .venv-serve/bin/vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 \
  --served-model-name q8 --host 127.0.0.1 --port "${PORT:-8014}" --dtype bfloat16 \
  --max-model-len 16384 --gpu-memory-utilization "${GPU_UTIL:-0.90}" --max-num-seqs "${MAX_SEQS:-64}"
