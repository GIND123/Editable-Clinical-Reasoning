"""LLM answer-leak judge for any case records (local server only), with a resumable verdict cache.

    python scripts/data/leak_judge_records.py --input data/processed/available/medcasereasoning.test.records.jsonl \
        --out data/interim/leak/medcasereasoning_test.leak.jsonl
    python scripts/data/leak_judge_records.py --input data/silver/public/medcasereasoning_train.silver.jsonl \
        --out data/interim/leak/medcasereasoning_train.leak.jsonl   # silver rows: {"record": ..., "graph": ...}

The string checks in eval/clinical_alignment.leak_type miss abbreviations ("ALL" for "B-ALL") and
decisive results left in the input (a positive monospot test, diagnostic histology). The PMC-CR audit
found such leaks in about a quarter of cases that passed the string checks, so every evaluation and
training set is judged with the same prompt used for PMC-CR (data/pmc_cases_build.LEAK_*).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clinblueprint.data.pmc_cases_build import LEAK_SCHEMA, LEAK_SYSTEM, LEAK_USER  # noqa: E402
from clinblueprint.data.records import CaseRecord  # noqa: E402
from clinblueprint.models.local_server import LocalChatClient, ServerConfig  # noqa: E402
from clinblueprint.schema.serialize import extract_json_object  # noqa: E402
from clinblueprint.utils.io import iter_jsonl  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--endpoint", default="http://127.0.0.1:8011/v1")
    ap.add_argument("--model", default="teacher")
    ap.add_argument("--concurrency", type=int, default=32)
    a = ap.parse_args()
    recs = []
    for row in iter_jsonl(a.input):
        recs.append(CaseRecord(**(row["record"] if "record" in row else row)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["case_id"] for r in iter_jsonl(out)} if out.exists() else set()
    todo = [r for r in recs if r.case_id not in done and r.final_dx]
    prov = "public" if all(r.provenance == "public" for r in recs) else "physionet"
    client = LocalChatClient(ServerConfig(endpoint=a.endpoint, model=a.model, concurrency=a.concurrency,
                                          temperature=0.0, max_tokens=300), prov)
    lock = threading.Lock()
    print(f"[leak-judge] {len(recs)} records, {len(done)} cached, {len(todo)} to judge", flush=True)
    with open(out, "a", encoding="utf-8") as fh:
        def work(rec: CaseRecord):
            res = client.chat([{"role": "system", "content": LEAK_SYSTEM},
                               {"role": "user", "content": LEAK_USER.format(dx=rec.final_dx.split("::", 1)[1],
                                                                            case=rec.note)}],
                              json_schema=LEAK_SCHEMA)
            if res.get("finish_reason") == "error":
                return None  # server unavailable: leave for a rerun
            v = extract_json_object(res["text"]) or {"leaks": True, "evidence": "judge_failed"}
            with lock:
                fh.write(json.dumps({"case_id": rec.case_id, "verdict": v}) + "\n")
                fh.flush()
            return v

        client.map(work, todo, label="leak-judge", progress_every=250)
    verdicts = [r["verdict"] for r in iter_jsonl(out)]
    print(f"[leak-judge] judged {len(verdicts)}; leaks {sum(bool(v.get('leaks')) for v in verdicts)}", flush=True)


if __name__ == "__main__":
    main()
