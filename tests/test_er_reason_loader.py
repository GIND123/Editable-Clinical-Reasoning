"""ER-Reason loader on synthetic files in both layouts (PhysioNet 1.1.0 and the GitHub repository).

All values below are invented; no credentialed data is used in tests.
"""

import csv
import json
from collections import Counter

from clinblueprint.data.er_reason import load_er_reason_cases, load_er_reason_sct, match_label
from clinblueprint.eval.sct_runner import _split, parse_likert

ER_COLS = ["patientdurablekey", "encounterkey", "primarychiefcomplaintname", "primaryeddiagnosisname",
           "One_Sentence_Extracted", "Discharge_Summary_Text", "Discharge_Summary_Year", "Imaging_Text", "Imaging_Year",
           "ED_Provider_Notes_Text", "ED_Provider_Notes_Year", "DepartureYearKeyValue", "ArrivalYearKey",
           "acuitylevel", "eddisposition"]


def _write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=header)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in header})


def _er_rows():
    return [
        {"patientdurablekey": "P1", "encounterkey": "E1", "primarychiefcomplaintname": "Chest pain",
         "primaryeddiagnosisname": "Pulmonary embolism", "One_Sentence_Extracted": "60M with pleuritic chest pain.",
         "Discharge_Summary_Text": "Admitted for pulmonary embolism, started on anticoagulation.",
         "Discharge_Summary_Year": "2150", "Imaging_Text": "Old CXR clear.", "Imaging_Year": "2148",
         "ED_Provider_Notes_Text": "HPI ...\nAssessment: pulmonary embolism", "ED_Provider_Notes_Year": "2150",
         "DepartureYearKeyValue": "2150", "ArrivalYearKey": "2097", "acuitylevel": "Emergent",
         "eddisposition": "Admit"},
        {"patientdurablekey": "P1", "encounterkey": "E2", "primarychiefcomplaintname": "Cough",
         "primaryeddiagnosisname": "Pneumonia", "One_Sentence_Extracted": "60M with cough and fever.",
         "ED_Provider_Notes_Year": "2151", "DepartureYearKeyValue": "2151", "acuitylevel": "Urgent",
         "eddisposition": "Discharge"},
        {"patientdurablekey": "P2", "encounterkey": "E3", "primarychiefcomplaintname": "Headache",
         "primaryeddiagnosisname": "Migraine", "One_Sentence_Extracted": "30F with headache.",
         "ED_Provider_Notes_Year": "2140", "DepartureYearKeyValue": "2140", "acuitylevel": "Urgent",
         "eddisposition": "Discharge"},
    ]


SCT_TEST = [{"encounterkey": "E1", "One_Sentence_Extracted": "60M with pleuritic chest pain.",
             "differential_1": "pulmonary embolism", "evidence_1": "D-dimer elevated",
             "differential_2": "pneumonia", "evidence_2": "CXR clear",
             "differential_3": "Arrythmia", "evidence_3": "ECG sinus rhythm"},
            {"encounterkey": "E3", "One_Sentence_Extracted": "30F with headache.",
             "differential_1": "migraine", "evidence_1": "photophobia",
             "differential_2": "subarachnoid hemorrhage", "evidence_2": "CT head negative"}]


def _v110(tmp_path):
    _write(tmp_path / "er_reason.csv", ER_COLS, _er_rows())
    _write(tmp_path / "icd10_codes.csv", ["patientdurablekey", "encounterkey", "diagnosisname", "type", "value",
                                          "displaystring"],
           [{"patientdurablekey": "P1", "encounterkey": "E1", "type": "ICD-10-CM", "value": "I26.99",
             "displaystring": "Pulmonary embolism"}])
    hdr = ["encounterkey", "One_Sentence_Extracted"] + [f"{k}_{t}" for t in range(1, 6) for k in ("differential", "evidence")]
    _write(tmp_path / "sct_test.csv", hdr, SCT_TEST)
    traj = lambda d: json.dumps(d)  # noqa: E731
    _write(tmp_path / "sct_reasoning.csv", ["encounterkey", "differential", "evidence", "dxupdate", "rationale",
                                            "dxtrajectory"], [
        {"encounterkey": "E1", "differential": "pulmonary embolism", "evidence": "D-dimer elevated", "dxupdate": "2",
         "rationale": "sensitive marker", "dxtrajectory": traj({"pulmonary embolism": 1, "pneumonia": 2, "arrhythmia": 3})},
        # spelling differs from the slot name; joined by identical evidence text
        {"encounterkey": "E1", "differential": "pneumonia (community acquired)", "evidence": "CXR clear",
         "dxupdate": "-2", "rationale": "no infiltrate",
         "dxtrajectory": traj({"pulmonary embolism": 1, "arrythmia": 2, "pneumonia": 3})},
        # typo in gold and slot; joined through TYPO_FIXES / fuzzy name
        {"encounterkey": "E1", "differential": "arrhythmia", "evidence": "ECG: sinus rhythm", "dxupdate": "-1",
         "rationale": "no arrhythmia seen", "dxtrajectory": traj({"pulmonary embolism": 1, "pneumonia": 3, "arrhythmia": 2})},
        {"encounterkey": "E3", "differential": "migraine", "evidence": "photophobia", "dxupdate": "1",
         "rationale": "typical", "dxtrajectory": traj({"migraine": 1, "subarachnoid hemorrhage": 2})},
        {"encounterkey": "E3", "differential": "subarachnoid haemorrhage", "evidence": "CT head negative (early)",
         "dxupdate": "-1", "rationale": "CT sensitive early", "dxtrajectory": traj({"migraine": 1, "subarachnoid haemorrhage": 2})},
    ])


def test_v110_layout_aligns_gold_and_groups(tmp_path):
    _v110(tmp_path)
    stats = Counter()
    items = load_er_reason_sct(tmp_path, stats)
    assert len(items) == 5 and stats["gold_unmatched"] == 0 and stats["gold_rows_unused"] == 0
    assert stats["gold_by_evidence"] == 1 and stats["gold_by_fuzzy"] >= 1
    by = {i.item_id: i for i in items}
    assert by["er-sct:E1:1"].gold_update == 2 and by["er-sct:E1:2"].gold_update == -2
    assert by["er-sct:E1:3"].hypothesis == "Arrhythmia" and by["er-sct:E1:3"].gold_update == -1
    # trajectory names are mapped onto the slot differential (spelling variants included)
    assert by["er-sct:E1:2"].gold_ranking == ["pulmonary embolism", "Arrhythmia", "pneumonia"]
    assert by["er-sct:E3:2"].gold_ranking == ["migraine", "subarachnoid hemorrhage"]
    assert {i.group_id for i in items} == {"P1", "P2"} and stats["patients"] == 2


def test_github_layout_still_loads(tmp_path):
    _write(tmp_path / "er_reason.csv", ER_COLS, _er_rows())
    hdr = ["encounterkey", "One_Sentence_Extracted"] + [f"{k}_{t}" for t in range(1, 6) for k in ("differential", "evidence")]
    _write(tmp_path / "annotated_sct.csv", hdr, SCT_TEST)
    _write(tmp_path / "sct-annotations.csv", ["encounterkey"], [{"encounterkey": "E1"}])
    _write(tmp_path / "gt_clean.csv", ["encounterkey", "differential", "dxupdate", "dxtrajectory"],
           [{"encounterkey": "E1", "differential": "pulmonary embolism", "dxupdate": "2",
             "dxtrajectory": json.dumps({"pulmonary embolism": 1, "pneumonia": 2})}])
    _write(tmp_path / "sct_cleaned_annotations.csv", ["encounterkey", "differential", "rationale"],
           [{"encounterkey": "E1", "differential": "pulmonary embolism", "rationale": "r"}])
    items = load_er_reason_sct(tmp_path)
    assert {i.case_id for i in items} == {"er:E1"}            # key list restricts encounters
    pe = next(i for i in items if i.hypothesis == "pulmonary embolism")
    assert pe.gold_update == 2 and pe.physician_rationale == "r"


def test_prior_years_mode_drops_same_year_notes(tmp_path):
    _v110(tmp_path)
    strict = {c.case_id: c for c in load_er_reason_cases(tmp_path)}
    legacy = {c.case_id: c for c in load_er_reason_cases(tmp_path, "one_liner_plus_history")}
    e1 = strict["er:E1"]
    assert "Old CXR clear" in e1.note and "anticoagulation" not in e1.note   # 2148 kept, 2150 (visit year) dropped
    assert e1.meta["history_notes_used"] == 1 and e1.meta["history_notes_dropped"] == 1
    assert not e1.meta["label_in_input"]
    assert legacy["er:E1"].meta["label_in_input"]                            # same-year summary leaks the answer
    assert e1.patient_id == "P1" and e1.meta["icd10"][0]["code"] == "I26.99"
    assert "Assessment" not in e1.note                                       # ED note never in this mode


def test_match_label_and_likert_parser():
    assert match_label("Arrythmia", ["arrhythmia", "pneumonia"]) == "arrhythmia"
    assert match_label("subarachnoid haemorrhage", ["subarachnoid hemorrhage"]) == "subarachnoid hemorrhage"
    assert match_label("sepsis", ["pneumonia"]) is None
    assert parse_likert("-2") == -2 and parse_likert("Answer: +1") == 1 and parse_likert("0.") == 0
    assert parse_likert("much less likely") is None and parse_likert("0.5") is None and parse_likert("12") is None


def test_dev_test_split_never_shares_a_patient():
    rows = [{"case_id": f"er:E{i}", "group_id": f"P{i // 2}", "gold_update": 1} for i in range(40)]
    dev, dv, te, g = _split(rows, 0.3, 0)
    assert {g(r) for r in dv}.isdisjoint({g(r) for r in te}) and len(dev) == 6


class _FakeClient:
    """Stands in for LocalChatClient: records the schema and returns a canned link answer."""

    def __init__(self, text):
        self.text, self.schemas = text, []

    def chat(self, messages, temperature=None, json_schema=None, max_tokens=None, **kw):
        self.schemas.append(json_schema)
        return {"text": self.text}


def test_link_step_is_constrained_to_candidate_names():
    from clinblueprint.edits.ops import apply_edit
    from clinblueprint.edits.types import Edit, EditClass, EditMode, EditOp, ExpectedEffect
    from clinblueprint.models.drafter import ServerGraphDrafter, link_schema, parse_links
    from clinblueprint.schema import ReasoningGraph
    from clinblueprint.schema.graph import dx_key

    s = link_schema(["pulmonary embolism", "pneumonia"])
    assert s["properties"]["links"]["items"]["properties"]["leaf"]["enum"] == ["pulmonary embolism", "pneumonia"]
    assert parse_links('{"links": [{"leaf": "a"}]}') == [{"leaf": "a"}]
    assert parse_links('[{"leaf": "a"}]') == [{"leaf": "a"}]
    assert parse_links('["finding": "x", "supports", 0.9]') == []          # malformed v0.1 output seen on 9 Dec

    client = _FakeClient('{"links": [{"leaf": "Pulmonary Embolism", "relation": "supports", "strength": 0.9, '
                         '"claim": "D-dimer"}]}')
    d = ServerGraphDrafter(client)
    fixed = [dx_key("open", "pulmonary embolism"), dx_key("open", "pneumonia")]
    G = apply_edit(ReasoningGraph(case_id="c"), Edit(
        edit_id="e", case_id="c", op=EditOp.INSERT, mode=EditMode.ASSERTION, edit_class=EditClass.NEW_FINDING,
        new_text="D-dimer elevated", measured_dx=fixed[0], expected_effect=ExpectedEffect.NO_CHANGE))
    G2 = d.link_new_observation(G, G.meta["last_inserted"], "vignette", candidates=fixed)
    assert client.schemas[0]["properties"]["links"]["items"]["properties"]["leaf"]["enum"] == \
        ["pulmonary embolism", "pneumonia"]                                    # plain names, schema sent
    assert [dd.leaf for dd in G2.diagnoses.values()] == ["pulmonary embolism"]  # mapped to the candidate key
    assert len(G2.rationales) == 1
