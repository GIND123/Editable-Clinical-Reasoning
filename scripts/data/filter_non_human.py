"""Remove veterinary case reports from the PMC-CR benchmark and list those in MedCaseReasoning.

    python scripts/data/filter_non_human.py            # report only
    python scripts/data/filter_non_human.py --apply    # rewrite the PMC-CR record files (backup kept)

Europe PMC's "Case Reports" publication type includes veterinary reports, and the PMC-CR harvest query had no
human-subject filter (the builder now drops them as "non_human"). PMC-CR is this project's own benchmark, so its
processed files are filtered in place; the originals go to data/interim/pmc_cr/pre_species_filter/.
MedCaseReasoning is a published benchmark, so its files are left as released: its flagged cases are listed for a
human-only sensitivity analysis. Writes configs/data/non_human_cases.json (public metadata only: dataset,
split, case id, PMCID, journal, title, reason).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from clinblueprint.data.species import non_human_reason  # noqa: E402

PMC = {"train": ROOT / "data/processed/public/pmc_cr.train.records.jsonl",
       "temporal_test": ROOT / "data/processed/public/pmc_cr.temporal_test.records.jsonl"}
MCR = {s: ROOT / f"data/processed/available/medcasereasoning.{s}.records.jsonl" for s in ("train", "val", "test")}
LIST = ROOT / "configs/data/non_human_cases.json"


def scan(path: Path, dataset: str, split: str):
    keep, flagged = [], []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        why = non_human_reason(r.get("meta") or {}, r.get("note") or "")
        if why:
            m = r.get("meta") or {}
            flagged.append({"dataset": dataset, "split": split, "case_id": r["case_id"], "pmcid": m.get("pmcid"),
                            "journal": m.get("journal"), "title": m.get("title"), "reason": why})
        else:
            keep.append(line)
    return keep, flagged


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    prev = json.loads(LIST.read_text()) if LIST.exists() else {"cases": []}
    listed = {(c["dataset"], c["case_id"]): c for c in prev["cases"]}
    for split, path in PMC.items():
        keep, flagged = scan(path, "pmc_cr", split)
        for c in flagged:
            listed[("pmc_cr", c["case_id"])] = c
        print(f"pmc_cr {split}: {len(keep) + len(flagged)} records, {len(flagged)} non-human", flush=True)
        if a.apply and flagged:
            bak = ROOT / "data/interim/pmc_cr/pre_species_filter" / path.name
            bak.parent.mkdir(parents=True, exist_ok=True)
            if not bak.exists():
                shutil.copy2(path, bak)
            tmp = path.with_suffix(".tmp")
            tmp.write_text("".join(keep), encoding="utf-8")
            tmp.replace(path)
    for split, path in MCR.items():
        if path.exists():
            keep, flagged = scan(path, "medcasereasoning", split)
            for c in flagged:
                listed[("medcasereasoning", c["case_id"])] = c
            print(f"medcasereasoning {split}: {len(keep) + len(flagged)} records, {len(flagged)} non-human "
                  "(files unchanged)", flush=True)
    cases = sorted(listed.values(), key=lambda c: (c["dataset"], c["split"], c["case_id"]))
    out = {"note": "Veterinary case reports found by clinblueprint.data.species.non_human_reason. PMC-CR: removed "
                   "from the processed benchmark. MedCaseReasoning: kept as released; excluded in human-only "
                   "sensitivity analyses.",
           "counts": {f"{d}.{s}": n for (d, s), n in Counter((c["dataset"], c["split"]) for c in cases).items()},
           "cases": cases}
    if a.apply:
        build = ROOT / "data/processed/public/pmc_cr.build_report.json"
        if build.exists():
            rep = json.loads(build.read_text())
            rep["non_human_removed"] = {s: sum(c["dataset"] == "pmc_cr" and c["split"] == s for c in cases)
                                        for s in PMC}
            build.write_text(json.dumps(rep, indent=2))
        LIST.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
        print(f"wrote {LIST.relative_to(ROOT)}: {out['counts']}")


if __name__ == "__main__":
    main()
