"""Link DiReCT notes to MIMIC-IV subject_ids (needed for patient-level CV and for
excluding DiReCT patients from MIMIC-IV-Note silver data).

Matches each DiReCT note's HPI (input2) against MIMIC-IV-Note discharge
summaries by a normalised prefix + fuzzy confirmation. Runs locally only.

    python scripts/data/link_direct_subjects.py \
        --direct data/raw/physionet/mimic-iv-ext-direct/samples \
        --discharge data/raw/physionet/mimic-iv-note/note/discharge.csv.gz \
        --out data/processed/direct_subject_map.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from clinblueprint.data.direct import load_direct


def norm(s: str, n: int = 160) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())[:n]


def main() -> None:
    import pandas as pd
    from rapidfuzz import fuzz

    ap = argparse.ArgumentParser()
    ap.add_argument("--direct", required=True)
    ap.add_argument("--discharge", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_score", type=float, default=90.0)
    a = ap.parse_args()
    recs = load_direct(a.direct)
    unresolved = [r for r in recs if not r.patient_id]
    want = defaultdict(list)
    for rec in unresolved:
        hpi = rec.sections.get("History of Present Illness", "")
        key = norm(hpi, 60)
        if key:
            want[key].append((rec.meta["file"], hpi[:400].lower()))
    matches = defaultdict(set)
    if want:
        for chunk in pd.read_csv(a.discharge, chunksize=5000, usecols=["subject_id", "text"]):
            for subject_id, text in chunk[["subject_id", "text"]].itertuples(index=False, name=None):
                t = norm(text, 10**9)
                for key, cases in want.items():
                    if key in t:
                        for filename, hpi in cases:
                            if fuzz.partial_ratio(hpi, text.lower()) >= a.min_score:
                                matches[filename].add(str(subject_id))
    found = {filename: next(iter(subjects)) for filename, subjects in matches.items() if len(subjects) == 1}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(found, indent=1), encoding="utf-8")
    print(f"linked {len(found)}/{len(unresolved)} previously unresolved notes; "
          f"unmatched or ambiguous: {len(unresolved) - len(found)}")


if __name__ == "__main__":
    main()
