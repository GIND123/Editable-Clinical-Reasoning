#!/usr/bin/env bash
# Local MedGemma 2 4B (E4B) server for evaluation, text only, localhost only.
#   bash scripts/serve_medgemma2.sh                        # base model, served as "medgemma2"
#   ADAPTER=outputs/sft/<run>/adapter bash scripts/serve_medgemma2.sh   # adds the LoRA as "clinblueprint"
#   EXTRA_LORA="name=path [name=path]" adds more adapters (with or without ADAPTER)
# NVML_COMPAT: directory holding a libnvidia-ml.so.1 that matches the loaded kernel driver. Needed only
# when the driver package was upgraded without a reboot (nvidia-smi: "Driver/library version mismatch"),
# because vLLM detects CUDA through NVML.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
if [[ -n "${NVML_COMPAT:-}" ]]; then export LD_LIBRARY_PATH="${NVML_COMPAT}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
MODULES=()
[[ -n "${ADAPTER:-}" ]] && MODULES+=("clinblueprint=${ADAPTER}")
read -r -a EXTRA <<< "${EXTRA_LORA:-}"
MODULES+=("${EXTRA[@]}")
LORA_ARGS=()
if (( ${#MODULES[@]} )); then
  LORA_ARGS=(--enable-lora --lora-modules "${MODULES[@]}" --max-lora-rank "${MAX_LORA_RANK:-32}" --max-loras 2)
fi
exec .venv-serve/bin/vllm serve google/medgemma-2-E4B-it --revision 394ee9f08c07a240872abc64a7b63e0bb8cbc13b \
  --served-model-name medgemma2 --host 127.0.0.1 --port "${PORT:-8013}" \
  --limit-mm-per-prompt '{"image": 0, "audio": 0, "video": 0}' \
  --max-model-len 16384 --gpu-memory-utilization "${GPU_UTIL:-0.90}" --max-num-seqs 128 \
  "${LORA_ARGS[@]}"
