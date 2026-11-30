#!/usr/bin/env bash
# Hand the GPU from the teacher to training once the public data chain has finished.
#   1. wait for scripts/data/run_public_data_chain.sh to finish (PMC-CR silver graphs)
#   2. stop teacher clients and the (supervised) teacher server; wait for GPU memory to free
#   3. clinical-alignment gate on the final silver graphs (abort training if it fails)
#   4. export the clinician review sheet (100 graphs, half per source)
#   5. train the public adapter (configs/train/sft_public_qwen3_4b.yaml)
set -uo pipefail
cd "$(dirname "$0")/.."
log() { echo "[handoff] $* $(date)"; }

until grep -q -E "PMC-CR silver (done|failed)|build failed" outputs/logs/public_data_chain.log 2>/dev/null; do sleep 30; done
grep -q "PMC-CR silver done" outputs/logs/public_data_chain.log || { log "data chain failed; not training"; exit 1; }
log "data chain finished"

pkill -f "clinblueprint build-silver"; sleep 5
# LLM leak verdicts for every MedCaseReasoning silver case (incremental; earlier verdicts are cached)
while pgrep -f "leak_judge_records.py" > /dev/null; do sleep 15; done
.venv/bin/python -I scripts/data/leak_judge_records.py --input data/silver/public/medcasereasoning_train.silver.jsonl \
  --out data/interim/leak/medcasereasoning_train.leak.jsonl --concurrency 48 >> outputs/logs/leak_mcr_test.log 2>&1
log "leak verdicts complete"
pkill -f "serve_teacher_supervised.sh"; sleep 2
pkill -f "bin/vllm serve Qwen/Qwen3.8-27B-FP8"
for i in $(seq 1 60); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  [ "${used:-99999}" -lt 2000 ] && break; sleep 5
done
log "teacher stopped (GPU memory used: ${used} MiB)"

.venv/bin/clinblueprint audit-clinical --config configs/eval/clinical_audit.yaml --set output_dir=outputs/audit/clinical/silver_final \
  > outputs/logs/audit_silver_final.log 2>&1
.venv/bin/python - <<'EOF' || { log "clinical gate FAILED on silver graphs; not training"; exit 1; }
import json, sys
s = json.load(open("outputs/audit/clinical/silver_final/clinical_alignment.summary.json"))
gate = {"C1_grounding": (">=", 0.95), "C4_differential": (">=", 0.80), "C9_premature_closure": ("<=", 0.10)}
bad = []
for name, agg in s.items():
    for k, (op, thr) in gate.items():
        v = agg.get(k)
        if v is None or (op == ">=" and v < thr) or (op == "<=" and v > thr):
            bad.append(f"{name}.{k}={v}")
print("gate:", "PASS" if not bad else "FAIL " + ", ".join(bad))
sys.exit(1 if bad else 0)
EOF
log "clinical gate passed"

mkdir -p outputs/audit/clinician_review
.venv/bin/python scripts/export_audit_sheets.py silver --graphs data/silver/public/medcasereasoning_train.silver.jsonl \
  data/silver/public/pmc_cr_train.silver.jsonl --n 100 --out outputs/audit/clinician_review/silver_audit.csv \
  >> outputs/logs/audit_silver_final.log 2>&1

log "starting SFT"
.venv/bin/clinblueprint train-sft --config configs/train/sft_public_qwen3_4b.yaml > outputs/logs/sft_public.log 2>&1
code=$?
log "SFT exited with code $code"
exit $code
