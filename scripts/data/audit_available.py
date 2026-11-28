"""Write aggregate checks for the available-data run. No record IDs or text are emitted."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from clinblueprint.compliance.guard import suppress_small_cells
from clinblueprint.data.qa_suites import SUITES, load_suite
from clinblueprint.utils.io import iter_jsonl, write_json


def audit_raw(raw: Path, patients: set, note_ids: dict) -> dict:
    import pandas as pd

    cdm = json.loads((raw / "mimic-iv-ext-cdm/pathology_ids.json").read_text(encoding="utf-8"))
    cdm_ids = {int(hadm) for admissions in cdm.values() for hadm in admissions}
    admissions = pd.read_csv(raw / "mimiciv/hosp/admissions.csv.gz", usecols=["subject_id", "hadm_id"])
    cdm_admissions = admissions[admissions["hadm_id"].isin(cdm_ids)]
    result = {"mimic_iv_admissions": len(admissions),
              "cdm_admissions_linked": cdm_admissions["hadm_id"].nunique(),
              "cdm_patients_shared_with_direct": len(set(cdm_admissions["subject_id"].astype(str)) & patients)}
    matched = {}
    discharge = raw / "mimic-iv-note/note/discharge.csv.gz"
    result["mimic_note_raw_rows"] = 0
    for chunk in pd.read_csv(discharge, chunksize=50000, usecols=["note_id", "subject_id", "hadm_id"]):
        result["mimic_note_raw_rows"] += len(chunk)
        hits = chunk.loc[chunk["note_id"].isin(note_ids), ["note_id", "subject_id", "hadm_id"]]
        for note_id, patient, admission in hits.itertuples(index=False, name=None):
            matched[note_id] = (str(patient), admission)
    result["direct_note_ids_found_in_mimic_note"] = len(matched)
    result["direct_note_id_subject_disagreements"] = sum(note_ids[note_id] != value[0]
                                                        for note_id, value in matched.items())
    result["direct_note_admissions_in_cdm"] = sum(admission in cdm_ids for _, admission in matched.values())
    return result


def audit(root: Path, raw: Path | None = None) -> dict:
    folds = json.loads((root / "direct.folds.json").read_text(encoding="utf-8"))
    case_ids = set()
    patients = defaultdict(set)
    issues = Counter()
    categories = set()
    note_ids = {}
    missing_patients = duplicate_cases = mismatched_graph_ids = bad_spans = 0
    groundings = []
    for row in iter_jsonl(root / "direct.graphs.jsonl"):
        record, graph = row["record"], row["graph"]
        case_id = record["case_id"]
        duplicate_cases += case_id in case_ids
        case_ids.add(case_id)
        categories.add(record["category"])
        mismatched_graph_ids += case_id != graph["case_id"]
        if record["patient_id"]:
            patients[record["patient_id"]].add(folds[case_id])
            if note_id := record["meta"].get("note_id"):
                note_ids[note_id] = record["patient_id"]
        else:
            missing_patients += 1
        groundings.append(row["check"]["grounding"])
        issues.update(row["check"]["codes"])
        for obs in graph["observations"].values():
            span = obs.get("span")
            if span is not None:
                start, end = span["start"], span["end"]
                bad_spans += not (0 <= start < end <= len(record["note"])
                                  and record["note"][start:end] == span["text"])

    preparation = json.loads((root / "prepare_report.json").read_text(encoding="utf-8"))
    result = {
        "direct": {
            "excluded_unlinked": preparation["direct"]["excluded_unlinked"],
            "cases": len(groundings), "patients_with_id": len(patients), "categories": len(categories),
            "missing_patient_ids": missing_patients, "duplicate_case_ids": duplicate_cases,
            "patients_in_multiple_folds": sum(len(values) > 1 for values in patients.values()),
            "fold_sizes": dict(sorted(Counter(folds.values()).items())),
            "extra_fold_ids": len(folds.keys() - case_ids), "mismatched_graph_ids": mismatched_graph_ids,
            "inconsistent_populated_spans": bad_spans, "graph_issues": dict(issues),
            "mean_case_grounding": sum(groundings) / len(groundings),
        },
    }
    mcr_ids = {}
    for split in ("train", "test"):
        ids = [row["meta"].get("pmcid") for row in
               iter_jsonl(root / f"medcasereasoning.{split}.records.jsonl")]
        mcr_ids[split] = set(ids) - {None}
        result[f"medcasereasoning_{split}"] = {
            "rows": len(ids), "missing_pmcid": ids.count(None),
            "duplicate_pmcid_rows": len(ids) - ids.count(None) - len(mcr_ids[split]),
        }
    result["medcasereasoning_shared_pmcids"] = len(mcr_ids["train"] & mcr_ids["test"])
    result["mimic_cdm"] = {"records": sum(1 for _ in iter_jsonl(root / "mimic_cdm.records.jsonl"))}

    discharge = root / "mimic_note.records.jsonl"
    if discharge.is_file():
        ids = Counter(row["patient_id"] for row in iter_jsonl(discharge))
        result["mimic_note"] = {"records": sum(ids.values()), "patients": len(ids),
                                "subjects_shared_with_direct": len(ids.keys() & patients.keys())}
    if raw is not None:
        result["cross_source"] = audit_raw(raw, set(patients), note_ids)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=Path("data/processed/available"))
    parser.add_argument("--out", type=Path, default=Path("outputs/audit/available_data.json"))
    parser.add_argument("--raw-physionet", type=Path, help="Check cross-source IDs by scanning local files")
    parser.add_argument("--qa", action="store_true", help="Validate the configured QA evaluation splits")
    args = parser.parse_args()
    result = suppress_small_cells(audit(args.processed, args.raw_physionet))
    if args.qa:
        result["qa"] = {}
        for name in SUITES:
            items = load_suite(name)
            result["qa"][name] = {"items": len(items),
                                  "invalid_answers": sum(item.answer not in item.options for item in items)}
    write_json(args.out, result)


if __name__ == "__main__":
    main()
