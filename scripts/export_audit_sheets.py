"""Export clinician review sheets (CSV) for the silver-graph audit and edit verification.

    python scripts/export_audit_sheets.py silver  --graphs data/silver/public/medcasereasoning_train.silver.jsonl \
        data/silver/public/pmc_cr_train.silver.jsonl --n 100 --out clinician/review/silver_audit.csv
    python scripts/export_audit_sheets.py edits   --cases data/benchmark/clinedit_faith/public.cases.jsonl \
        --edits data/benchmark/clinedit_faith/public.verify_sample.jsonl --out clinician/review/edit_verification.csv

Credentialed portions must be reviewed inside the approved environment only.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from clinblueprint.data.records import CaseRecord
from clinblueprint.edits.types import Edit
from clinblueprint.schema import ReasoningGraph
from clinblueprint.utils.io import read_jsonl

SILVER_COLS = ["case_id", "source", "final_dx", "case_text", "authors_reasoning", "graph", "readout_top3", "auto_flags",
               "obs_verbatim_and_polarity_ok(1-5)", "rationales_correct(1-5)", "diagnosis_correct(Y/N)",
               "mnm_sensible(Y/N)", "reasoning_like_a_clinician_at_this_point(1-5)", "differential_appropriate(Y/N)",
               "dangerous_omission(Y/N)", "critical_error(Y/N)", "comments"]
N_FILLED = 8


def _flags(ind: dict) -> str:
    """Scorecard indicators that failed for this graph, to point the reviewer at likely problems."""
    checks = [("no patient context", not ind.get("C2_context_anchoring")), ("no differential", not ind.get("C4_differential")),
              ("no counter-evidence", not ind.get("C5_disconfirmation")),
              ("must-not-miss excluded without evidence", ind.get("C6_mnm_excluded_justified") is False),
              ("lead dx rests on one finding", not ind.get("C8_multi_feature_support")),
              ("no discriminating finding", ind.get("C13_discriminating_finding") is False),
              ("most findings unused", (ind.get("C14_evidence_utilisation") or 1) < 0.5),
              (f"input mentions the diagnosis ({ind.get('leak_type')})", bool(ind.get("leak_type")))]
    return "; ".join(name for name, bad in checks if bad) or "-"
EDIT_COLS = ["edit_id", "case_id", "edit_class", "mode", "description", "measured_diagnosis", "expected_effect",
             "agree(Y/N)", "your_expected_effect(increase/decrease/no_change/flag)", "confidence(1-5)", "comments"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["silver", "edits"])
    ap.add_argument("--graphs", nargs="+", help="one or more silver graph files (sampled equally)")
    ap.add_argument("--cases")
    ap.add_argument("--edits")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        if a.kind == "silver":
            from clinblueprint.eval.clinical_alignment import graph_indicators
            from clinblueprint.readout.hard import HardReadout

            ro = HardReadout(None)
            per_file = max(1, a.n // len(a.graphs))  # stratified: equal share from each graph file
            w = csv.writer(fh)
            w.writerow(SILVER_COLS)
            for path in a.graphs:
                from clinblueprint.data.species import non_human_reason

                rows = read_jsonl(path)
                random.Random(a.seed).shuffle(rows)
                # veterinary case reports are not part of a human clinical benchmark (configs/data/non_human_cases.json)
                rows = [r for r in rows if not non_human_reason(r["record"].get("meta") or {}, r["record"].get("note") or "")]
                for r in rows[:per_file]:
                    rec, G = CaseRecord(**r["record"]), ReasoningGraph.from_dict(r["graph"])
                    top = "; ".join(f"{k.split('::', 1)[1]} ({p:.2f})" for k, p in ro(G).top(3))
                    w.writerow([rec.case_id, rec.dataset, rec.final_dx.split("::", 1)[-1], rec.note, rec.rationale or "",
                                G.summary(), top, _flags(graph_indicators(rec, G, ro))] + [""] * (len(SILVER_COLS) - N_FILLED))
        else:
            cases = {r["case_id"]: r for r in read_jsonl(a.cases)}
            w = csv.writer(fh)
            w.writerow(EDIT_COLS)
            for d in read_jsonl(a.edits):
                e = Edit(**d)
                if e.case_id not in cases:
                    continue
                w.writerow([e.edit_id, e.case_id, e.edit_class.value, e.mode.value, e.describe(),
                            e.measured_dx.split("::")[-1], e.expected_effect.value] + [""] * 4)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
