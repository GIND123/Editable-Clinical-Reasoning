#!/usr/bin/env bash
# Local teacher server (localhost only). Public-data batch jobs (silver graphs, PMC case
# extraction, diagnosis-equivalence judging) call it through models/local_server.py.
# FP8 KV cache needs the Triton attention backend on sm_120 when nvcc < 12.8 (no FlashInfer JIT).
# Qwen3.8 ships an MTP head; speculative decoding raises throughput in the memory-bound regime.
# Judging on a shared GPU (short prompts, 20-token answers): MAX_LEN=2048 GPU_UTIL=0.50 \
#   EXTRA_ARGS="--cpu-offload-gb 10 --enforce-eager --max-num-seqs 64" keeps about 21 GB of the 31 GB weights on the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# NVML_COMPAT: see scripts/serve_medgemma2.sh (driver upgraded without a reboot)
if [[ -n "${NVML_COMPAT:-}" ]]; then export LD_LIBRARY_PATH="${NVML_COMPAT}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
exec .venv-serve/bin/vllm serve Qwen/Qwen3.8-27B-FP8 \
  --revision c3a462cc3d38cf351f3b26cbd763469eeb74ef81 \
  --served-model-name teacher --host 127.0.0.1 --port "${PORT:-8011}" \
  --max-model-len "${MAX_LEN:-20480}" --gpu-memory-utilization "${GPU_UTIL:-0.94}" \
  --kv-cache-dtype fp8 --attention-backend TRITON_ATTN \
  --max-num-seqs 128 ${PREFIX_CACHE:---enable-prefix-caching} \
  --max-num-batched-tokens "${BATCHED_TOKENS:-8192}" \
  --limit-mm-per-prompt '{"image":0,"video":0}' --reasoning-parser qwen3 \
  ${SPEC:+--speculative-config "$SPEC"} ${EXTRA_ARGS:-}
