#!/usr/bin/env bash
# Wait for running PMC-CR extraction passes, then build final PMC-CR splits and their silver graphs.
# Usage: bash scripts/data/run_public_data_chain.sh   (teacher server must be up: scripts/serve_teacher.sh)
set -uo pipefail
cd "$(dirname "$0")/../.."
while pgrep -f "build-pmc-cases --config .*pmc_cases_(train|temporal)_only" > /dev/null; do sleep 30; done
echo "[chain] extraction passes finished $(date)"
.venv/bin/clinblueprint build-pmc-cases --config configs/data/pmc_cases.yaml || { echo "[chain] build failed"; exit 1; }
echo "[chain] final PMC-CR build done $(date)"
.venv/bin/clinblueprint build-silver --config configs/data/silver_pmc_cr.yaml --set teacher.server.concurrency=56 \
  --set progress_every=250 || { echo "[chain] PMC-CR silver failed"; exit 1; }
echo "[chain] PMC-CR silver done $(date)"
