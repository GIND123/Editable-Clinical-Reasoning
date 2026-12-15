#!/usr/bin/env bash
# Download model weights to the local HF cache. Accept each model's licence on its HF page first
# (MedGemma / Gemma require accepting Google's terms). Pin revisions in configs/model/*.yaml.
# Gated repos need a token: export HF_TOKEN=... in the shell (never commit it).
set -euo pipefail
MODELS=(
  "Qwen/Qwen3-4B"
  "Qwen/Qwen3-8B"
  "google/medgemma-2-E4B-it"   # second family (Gemma 4; gated, HAI-DEF terms); pinned in configs/model/medgemma2_e4b.yaml
  "google/medgemma-4b-it"      # optional, MedGemma 1 (gated; licence not accepted on this account)
  "Qwen/Qwen3-32B"             # teacher (loaded in 4-bit)
)
for m in "${MODELS[@]}"; do
  echo "== $m"
  huggingface-cli download "$m" --exclude "*.gguf" >/dev/null && echo "   ok"
done
# Interpretability artefacts (optional)
# huggingface-cli download google/gemma-scope-2-4b-it
# huggingface-cli download saillab/medgemma-circuit-tools
