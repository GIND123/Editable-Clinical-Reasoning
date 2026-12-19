"""Convert the public SCT-Bench items (sctpublic, MIT licence) to SCTItem JSONL.

    python scripts/data/convert_sct_bench_public.py

Input: data/raw/sct_bench/public/data/sct_cleaned_full.csv (174 items: Adelaide SCT 102, Open Medical SCT 72).
The -2..+2 columns are the published expert scores on two scales: Adelaide gives aggregate credit (max 1),
Open Medical gives panel counts (10-11 experts). Credit = score(answer) / max score is the same for both, so
the scores are kept as ``panel`` floats and ``gold_update`` is the modal answer.

Each item is independent (classic SCT: every item starts again from the stem), so ``case_id`` is the item;
items that share a stem share ``group_id`` so dev/test splits never separate them. ``item_type`` marks
diagnostic items, which graph systems are scored on, apart from investigation and management items.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

LIKERT = [-2, -1, 0, 1, 2]
_LEAD = re.compile(r"^If you were (?:thinking of|considering)\s*:?\s*", re.I)
_INFO = re.compile(r"^And then you find\s*:?\s*", re.I)
_DX = re.compile(r"^a diagnosis of\s*:?\s*", re.I)
_INVESTIGATION = re.compile(r"^(?:the following (?:laboratory test|diagnostic study|investigation)|ordering|measuring|"
                            r"performing|ct\b|mri\b|monitoring)", re.I)
_MANAGEMENT = re.compile(r"^(?:recommending|treating|treatment|giving|initiating|commencing|starting|managing|"
                         r"transferring|admitting|referring|trialling|planning|using|further|thrombolysis|"
                         r"the following (?:treatment|management))|surgical intervention", re.I)


def classify(hypothesis: str) -> str:
    h = hypothesis.strip()
    if _DX.match(h):
        return "diagnosis"
    if _INVESTIGATION.search(h):
        return "investigation"
    if _MANAGEMENT.search(h):
        return "management"
    return "diagnosis"


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="data/raw/sct_bench/public/data/sct_cleaned_full.csv")
    ap.add_argument("--out", default="data/processed/sct_bench/sct_bench_public.sct.jsonl")
    a = ap.parse_args()
    df = pd.read_csv(a.input)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    kinds: Counter = Counter()
    with open(a.out, "w", encoding="utf-8") as fh:
        for _, r in df.iterrows():
            raw_h = _LEAD.sub("", str(r["question"])).strip()
            kind = classify(raw_h)
            kinds[kind] += 1
            hyp = re.sub(r"\s+", " ", _DX.sub("", raw_h)).strip()
            panel = {l: float(r[str(l)]) for l in LIKERT}
            top = max(panel.values())
            stem = str(r["sct_stem"]).strip()
            item = f"sct_bench_public:{r['question_id']}"
            fh.write(json.dumps({
                "item_id": item, "case_id": item, "vignette": stem, "hypothesis": hyp,
                "new_info": _INFO.sub("", str(r["additional_info"])).strip(),
                "panel": panel, "gold_update": next(l for l in LIKERT if panel[l] == top) if top > 0 else None,
                "group_id": "stem:" + hashlib.sha1(stem.encode()).hexdigest()[:12], "timestep": 1,
                "item_type": kind, "source": f"sct_bench_public:{r['source']}", "provenance": "public"}) + "\n")
    print(f"wrote {len(df)} items to {a.out}: {dict(kinds)}")


if __name__ == "__main__":
    main()
