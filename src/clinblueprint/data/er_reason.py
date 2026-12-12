"""ER-Reason (UCSF ED; PhysioNet credentialed; second-site validation).

Two file layouts are read.

PhysioNet release 1.1.0 (doi:10.13026/...; verified 8 Dec 2026, docs/DATA_AUDIT.md):
  er_reason.csv        one row per encounter (notes, one-liner, ED dx, acuity, disposition, year keys)
  icd10_codes.csv      ground-truth ICD-10-CM per encounter
  sct_test.csv         encounterkey, One_Sentence_Extracted, differential_1..5, evidence_1..5
  sct_reasoning.csv    one row per (encounter, differential): evidence, dxupdate (-2..+2),
                       physician rationale, dxtrajectory (dict dx -> rank, 1 = most likely)

GitHub repository (github.com/AlaaLab/ER-Reason), older names:
  icd_10_codes.csv, annotated_sct.csv, sct-annotations.csv (the 194 keys),
  sct_cleaned_annotations.csv (rationales), gt_clean.csv (dxupdate, dxtrajectory)

Licence note: PhysioNet lists ER-Reason under the Contributor Review Health
Data License. Local processing only; never in public weights.

Leakage. The current-visit ED provider note contains the assessment and
diagnosis, and the history-note columns are not all prior to the visit: their
year equals the visit year for 41-93% of encounters depending on note type, and
the ED diagnosis string appears in them for 17% of encounters (audit, 9 Dec
2026). Input modes:
  ``one_liner_plus_prior_years`` (default) one-liner plus history notes dated in a
      calendar year *before* the visit (anchor ``DepartureYearKeyValue``; the
      ``ArrivalYearKey`` field is on a different offset). Conservative: drops
      same-year prior notes along with same-admission ones.
  ``one_liner_plus_history`` all history notes (the earlier default; sensitivity
      analysis only).
  ``one_liner_only`` chief complaint and one-liner.
  ``ed_note_truncated`` ED note cut at the first assessment/MDM/diagnosis header.
Records whose input still contains the label string are marked
``meta.label_in_input``. Match the official final_diagnosis.py protocol before
reporting numbers.
"""

from __future__ import annotations

import difflib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from clinblueprint.data.records import CaseRecord, build_note
from clinblueprint.data.sct import SCTItem
from clinblueprint.schema.graph import dx_key, normalize_label

TYPO_FIXES = {  # copied from ER-Reason sct_eval.py so differential strings match gold
    "aspergillosus": "aspergillosis",
    "arrythmia": "arrhythmia",
    "Arrythmia": "Arrhythmia",
    "electrolyte-induced arrythmia": "electrolyte-induced arrhythmia",
    "intraparynchemal hemorrhage": "intraparenchymal hemorrhage",
    "intracranial hemorrhage:": "intracranial hemorrhage",
}
HISTORY_COLS = [  # (section name, text column, year column)
    ("Discharge Summary", "Discharge_Summary_Text", "Discharge_Summary_Year"),
    ("Progress Note", "Progress_Note_Text", "Progress_Note_Year"),
    ("H&P", "HP_Note_Text", "HP_Note_Year"),
    ("Echo", "Echo_Text", "Echo_Year"),
    ("Imaging", "Imaging_Text", "Imaging_Year"),
    ("Consult", "Consult_Text", "Consult_Year"),
    ("ECG", "ECG_Text", "ECG_Year"),
]
VISIT_YEAR_COLS = ("DepartureYearKeyValue", "ED_Provider_Notes_Year")
INPUT_MODES = ("one_liner_plus_prior_years", "one_liner_plus_history", "one_liner_only", "ed_note_truncated")
FUZZY_CUTOFF = 0.85
_ASSESS_RE = re.compile(r"\n\s*(assessment|medical decision making|mdm|impression|diagnos[ie]s|ed course)\b",
                        re.IGNORECASE)


def _fix(dx: str) -> str:
    s = str(dx).strip().rstrip(":").strip()
    return TYPO_FIXES.get(s, s)


def _norm(dx: str) -> str:
    return normalize_label(_fix(dx))


def _val(row, col) -> str:
    v = row.get(col)
    return "" if v is None or (isinstance(v, float) and v != v) else str(v)


def _year(v: str) -> Optional[float]:
    try:
        return float(v) if str(v).strip() else None
    except ValueError:
        return None


def _find(root: Path, *names: str) -> Optional[Path]:
    for n in names:
        if (root / n).exists():
            return root / n
    return None


def _read(path: Path):
    import pandas as pd

    return pd.read_csv(path, dtype=str, keep_default_na=False)


def match_label(name: str, options: Sequence[str], cutoff: float = FUZZY_CUTOFF) -> Optional[str]:
    """Return the option naming the same diagnosis: exact after normalisation, else the closest spelling."""
    n = _norm(name)
    by = {_norm(o): o for o in options}
    if n in by:
        return by[n]
    close = difflib.get_close_matches(n, list(by), n=1, cutoff=cutoff)
    return by[close[0]] if close else None


def visit_year(row) -> Optional[float]:
    for c in VISIT_YEAR_COLS:
        y = _year(_val(row, c))
        if y is not None:
            return y
    return None


def load_er_reason_cases(root: str | Path, input_mode: str = "one_liner_plus_prior_years",
                         max_chars_per_note: int = 6000) -> List[CaseRecord]:
    if input_mode not in INPUT_MODES:
        raise ValueError(f"input_mode must be one of {INPUT_MODES}")
    root = Path(root)
    df = _read(root / "er_reason.csv")
    icd: Dict[str, List[Dict[str, str]]] = {}
    icd_path = _find(root, "icd10_codes.csv", "icd_10_codes.csv")
    if icd_path is not None:
        for r in _read(icd_path).to_dict("records"):
            icd.setdefault(str(r["encounterkey"]).strip(), []).append(
                {"code": r.get("value"), "name": r.get("displaystring")})
    out: List[CaseRecord] = []
    for row in df.to_dict("records"):
        enc = str(row["encounterkey"]).strip()
        secs = [("Chief Complaint", _val(row, "primarychiefcomplaintname")),
                ("One-liner", _val(row, "One_Sentence_Extracted"))]
        vy = visit_year(row)
        used = dropped = 0
        if input_mode == "one_liner_plus_prior_years":
            for name, col, ycol in HISTORY_COLS:
                txt = _val(row, col)
                if not txt:
                    continue
                y = _year(_val(row, ycol))
                if vy is not None and y is not None and y < vy:
                    secs.append((f"Prior {name} (earlier year)", txt[:max_chars_per_note]))
                    used += 1
                else:
                    dropped += 1
        elif input_mode == "one_liner_plus_history":
            for name, col, _ in HISTORY_COLS:
                if _val(row, col):
                    secs.append((f"Prior {name}", _val(row, col)[:max_chars_per_note]))
                    used += 1
        elif input_mode == "ed_note_truncated":
            ed = _val(row, "ED_Provider_Notes_Text")
            m = _ASSESS_RE.search(ed)
            secs.append(("ED Provider Note (truncated)", (ed[:m.start()] if m else ed)[:max_chars_per_note]))
        note, offs = build_note([s for s in secs if s[1]])
        label = _val(row, "primaryeddiagnosisname")
        out.append(CaseRecord(
            case_id=f"er:{enc}", dataset="er_reason", provenance="physionet",
            patient_id=_val(row, "patientdurablekey") or None, note=note, sections=dict(secs),
            section_offsets=offs, final_dx=dx_key("open", label), split="test",
            meta={"icd10": icd.get(enc, []), "acuity": _val(row, "acuitylevel"),
                  "disposition": _val(row, "eddisposition"), "input_mode": input_mode, "visit_year": vy,
                  "history_notes_used": used, "history_notes_dropped": dropped,
                  "label_in_input": bool(label) and normalize_label(label) in normalize_label(note)},
        ))
    return out


def _gold_rows(root: Path) -> List[Dict[str, str]]:
    """Physician gold, one dict per (encounter, differential): dxupdate, dxtrajectory, rationale, evidence."""
    p = _find(root, "sct_reasoning.csv")
    if p is not None:
        return [{k: str(v) for k, v in r.items()} for r in _read(p).to_dict("records")]
    gt = _read(root / "gt_clean.csv").to_dict("records")
    rats: Dict = {}
    rp = _find(root, "sct_cleaned_annotations.csv")
    if rp is not None:
        for r in _read(rp).to_dict("records"):
            rats[(str(r["encounterkey"]).strip(), _norm(r["differential"]))] = r.get("rationale", "")
    for r in gt:
        r["rationale"] = rats.get((str(r["encounterkey"]).strip(), _norm(r["differential"])), "")
        r.setdefault("evidence", "")
    return gt


def _ranking(traj: str, differential: Sequence[str], stats: Counter) -> Optional[List[str]]:
    if not str(traj).strip():
        return None
    try:
        t = json.loads(traj)
    except json.JSONDecodeError:
        stats["trajectory_unparsed"] += 1
        return None
    ranked = []
    for name, rank in sorted(t.items(), key=lambda x: x[1]):  # rank 1 = most likely (verified: permutations)
        m = match_label(name, differential)
        if m is None:
            stats["trajectory_names_unmatched"] += 1
        ranked.append(m or _fix(name))
    return ranked


def load_er_reason_sct(root: str | Path, stats: Optional[Counter] = None) -> List[SCTItem]:
    """SCT items with gold aligned to each (differential_t, evidence_t) slot.

    Gold rows are matched to a slot by normalised diagnosis name, then by identical evidence text,
    then by the closest spelling of the diagnosis (``FUZZY_CUTOFF``). ``stats`` counts each route
    and anything left unmatched; trajectory names are mapped onto the slot differential the same way
    so rankings compare like with like. ``group_id`` is the patient key from er_reason.csv.
    """
    root = Path(root)
    stats = stats if stats is not None else Counter()
    ann_path = _find(root, "sct_test.csv", "annotated_sct.csv")
    if ann_path is None:
        raise FileNotFoundError(f"no sct_test.csv or annotated_sct.csv under {root}")
    ann = _read(ann_path)
    keys_path = _find(root, "sct-annotations.csv")
    keys = (set(_read(keys_path)["encounterkey"].str.strip()) if keys_path is not None
            else set(ann["encounterkey"].str.strip()))
    groups: Dict[str, str] = {}
    if (root / "er_reason.csv").exists():
        import pandas as pd

        g = pd.read_csv(root / "er_reason.csv", dtype=str, keep_default_na=False,
                        usecols=["encounterkey", "patientdurablekey"])
        groups = dict(zip(g["encounterkey"].str.strip(), g["patientdurablekey"].str.strip()))

    gold_by_enc: Dict[str, List[Dict[str, str]]] = {}
    for r in _gold_rows(root):
        gold_by_enc.setdefault(str(r["encounterkey"]).strip(), []).append(r)

    items: List[SCTItem] = []
    ann = ann.drop_duplicates("encounterkey")
    for row in ann.to_dict("records"):
        enc = str(row["encounterkey"]).strip()
        if enc not in keys:
            continue
        dxs = [_fix(row[f"differential_{t}"]) for t in range(1, 6) if _val(row, f"differential_{t}").strip()]
        golds = list(gold_by_enc.get(enc, []))
        for t in range(1, 6):
            dx, ev = _val(row, f"differential_{t}").strip(), _val(row, f"evidence_{t}").strip()
            if not dx or not ev:
                continue
            dx = _fix(dx)
            g = next((r for r in golds if _norm(r["differential"]) == _norm(dx)), None)
            route = "name"
            if g is None:
                g = next((r for r in golds if " ".join(str(r.get("evidence", "")).split()) == " ".join(ev.split())), None)
                route = "evidence"
            if g is None:
                m = match_label(dx, [r["differential"] for r in golds])
                g = next((r for r in golds if r["differential"] == m), None) if m else None
                route = "fuzzy"
            stats[f"gold_by_{route}" if g is not None else "gold_unmatched"] += 1
            upd = None
            if g is not None and str(g.get("dxupdate", "")).strip():
                try:
                    upd = int(float(g["dxupdate"]))
                except ValueError:
                    stats["dxupdate_unparsed"] += 1
            if g is not None:
                golds.remove(g)
            items.append(SCTItem(
                item_id=f"er-sct:{enc}:{t}", case_id=f"er:{enc}", vignette=_val(row, "One_Sentence_Extracted"),
                hypothesis=dx, new_info=ev, gold_update=upd, timestep=t, differential=dxs,
                gold_ranking=_ranking(g.get("dxtrajectory", ""), dxs, stats) if g is not None else None,
                physician_rationale=(g.get("rationale") or None) if g is not None else None,
                group_id=groups.get(enc), source="er_reason_sct", provenance="physionet",
            ))
        stats["gold_rows_unused"] += len(golds)
    stats["items"] = len(items)
    stats["encounters"] = len({i.case_id for i in items})
    stats["patients"] = len({i.group_id for i in items if i.group_id})
    return items
