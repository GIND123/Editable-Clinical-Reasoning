"""Write DiReCT CaseRecords (no graphs) for held-out evaluation of models never trained on DiReCT.

    python scripts/data/export_direct_records.py [--graphs data/processed/available/direct.graphs.jsonl]

Output: data/processed/available/direct.all.records.jsonl (local only; PhysioNet credentialed).
The public v0.1 model saw no DiReCT text, so every retained case is held out for it; fold 0 remains
the benchmark split for models trained on DiReCT folds (data/benchmark/available/direct_fold0.cases.jsonl).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--graphs", default="data/processed/available/direct.graphs.jsonl")
    ap.add_argument("--out", default="data/processed/available/direct.all.records.jsonl")
    a = ap.parse_args()
    n = 0
    with open(a.graphs, encoding="utf-8") as fin, open(a.out, "w", encoding="utf-8") as fout:
        for line in fin:
            fout.write(json.dumps(json.loads(line)["record"]) + "\n")
            n += 1
    print(f"wrote {n} records to {Path(a.out)}")


if __name__ == "__main__":
    main()
