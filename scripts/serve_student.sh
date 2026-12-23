#!/usr/bin/env bash
# Local student server for evaluation: Qwen3-4B (pinned) + the ClinBlueprint LoRA adapter, localhost only.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
ADAPTER=${ADAPTER:-outputs/sft/public_qwen3_4b_v0_1/adapter}
# EXTRA_LORA: more "name=path" adapters served alongside, e.g. EXTRA_LORA="cb_v0_2_link=outputs/sft/public_qwen3_4b_v0_2_link/adapter"
# EXTRA_ARGS: further vllm serve flags, e.g. "--cpu-offload-gb 4" on a shared GPU
# NVML_COMPAT: see scripts/serve_medgemma2.sh (driver upgraded without a reboot)
if [[ -n "${NVML_COMPAT:-}" ]]; then export LD_LIBRARY_PATH="${NVML_COMPAT}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
exec .venv-serve/bin/vllm serve Qwen/Qwen3-4B --revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --served-model-name base --host 127.0.0.1 --port "${PORT:-8012}" \
  --enable-lora --lora-modules "clinblueprint=${ADAPTER}" ${EXTRA_LORA:-} --max-lora-rank 32 --max-loras 2 \
  --max-model-len 16384 --gpu-memory-utilization "${GPU_UTIL:-0.90}" --max-num-seqs 128 ${EXTRA_ARGS:-}
